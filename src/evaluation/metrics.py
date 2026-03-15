"""
目标检测评估指标：mAP、AP50、AP75、各类 AP、Precision/Recall。
与训练/验证共用同一套逻辑，输入为预测与 GT 的列表（每图一组）。
"""
from __future__ import annotations

from typing import Any

import torch
from torchvision.ops import box_iou


def _boxes_to_tensor(boxes: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """将 list of (N,4) 或 (N,4) 合并为 (total, 4)，空则 (0,4)。"""
    if isinstance(boxes, torch.Tensor):
        return boxes if boxes.dim() == 2 else boxes.unsqueeze(0)
    if not boxes:
        return torch.zeros(0, 4, dtype=torch.float32)
    return torch.cat([b.view(-1, 4) for b in boxes], dim=0)


def _compute_ap_one_class(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float,
    num_gt: int,
) -> tuple[float, float, float]:
    """
    单类别 AP（及 P/R）：pred 与 gt 均为该类的 (N,4) xyxy、同尺度。
    返回 (AP, precision, recall)；若无 GT 则 recall=1，AP 按约定取 0 或 1。
    """
    if num_gt == 0:
        if pred_boxes.numel() == 0:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 1.0
    if pred_boxes.numel() == 0:
        return 0.0, 0.0, 0.0

    # 按分数降序
    order = pred_scores.argsort(descending=True)
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]

    is_tp = torch.zeros(pred_boxes.size(0), dtype=torch.bool, device=pred_boxes.device)
    gt_matched = torch.zeros(gt_boxes.size(0), dtype=torch.bool, device=gt_boxes.device)
    ious = box_iou(pred_boxes, gt_boxes)  # (P, G)

    for i in range(pred_boxes.size(0)):
        if gt_matched.all():
            break
        iou_row = ious[i]
        max_iou, max_j = iou_row.max(dim=0)
        if max_iou >= iou_threshold:
            if not gt_matched[max_j]:
                is_tp[i] = True
                gt_matched[max_j] = True

    tp_cum = is_tp.cumsum(0).float()
    fp_cum = (1 - is_tp.float()).cumsum(0)
    precision = tp_cum / (tp_cum + fp_cum).clamp(min=1e-6)
    recall = tp_cum / num_gt
    # AP = 面积 under P-R（梯形近似）
    ap = _area_under_pr(precision.cpu().numpy(), recall.cpu().numpy())
    final_p = precision[-1].item() if len(precision) else 0.0
    final_r = recall[-1].item() if len(recall) else 0.0
    return ap, final_p, final_r


def _area_under_pr(p: list[float] | list[int], r: list[float] | list[int]) -> float:
    """P、R 为单调的数组（通常 R 升序），求 PR 曲线下面积。"""
    import numpy as np
    p_arr = np.asarray(p, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    if len(p_arr) < 2:
        return float(p_arr[0]) if len(p_arr) == 1 else 0.0
    # 按 recall 升序后，用梯形公式
    idx = np.argsort(r_arr)
    r_arr = r_arr[idx]
    p_arr = p_arr[idx]
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(_trapz(p_arr, r_arr))


def compute_detection_metrics(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    num_classes: int,
    iou_thresholds: list[float] | None = None,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """
    计算检测指标。
    preds / gts: 每项为 {"boxes": (N,4) xyxy 同尺度, "labels": (N,) 0-indexed}，可含 "scores": (N,)。
    所有 box 需同一尺度（如归一化 0~1 或像素），保证 IoU 一致即可。
    iou_thresholds: 如 [0.5, 0.75] 得到 AP50、AP75；mAP 为这些阈值的平均。
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.75]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    # 按类别汇总 pred / gt
    per_class_pred: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(num_classes)]
    per_class_gt: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]

    for pred, gt in zip(preds, gts):
        p_boxes = pred["boxes"]
        p_labels = pred["labels"]
        p_scores = pred.get("scores")
        if p_scores is None and p_boxes.numel() > 0:
            p_scores = torch.ones(p_boxes.size(0), device=p_boxes.device)
        g_boxes = gt["boxes"]
        g_labels = gt["labels"]
        for c in range(num_classes):
            pm = p_labels == c
            if pm.any():
                per_class_pred[c].append((p_boxes[pm], p_scores[pm] if p_scores is not None else torch.ones(pm.sum(), device=p_boxes.device)))
            gm = g_labels == c
            if gm.any():
                per_class_gt[c].append(g_boxes[gm])
    for c in range(num_classes):
        if not per_class_gt[c]:
            per_class_pred[c] = []

    results: dict[str, Any] = {
        "per_class": [],
        "AP50": 0.0,
        "AP75": 0.0,
        "mAP": 0.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    aps_by_iou: dict[float, list[float]] = {iou: [] for iou in iou_thresholds}

    for c in range(num_classes):
        pred_list = per_class_pred[c]
        gt_list = per_class_gt[c]
        num_gt = sum(g.size(0) for g in gt_list)
        all_p_boxes = _boxes_to_tensor([p[0] for p in pred_list])
        all_p_scores = torch.cat([p[1] for p in pred_list], dim=0) if pred_list else torch.zeros(0)
        all_g_boxes = _boxes_to_tensor(gt_list)

        class_ap: dict[str, float] = {"class": class_names[c] if c < len(class_names) else str(c)}
        for iou in iou_thresholds:
            ap, prec, rec = _compute_ap_one_class(
                all_p_boxes, all_p_scores, all_g_boxes, iou, num_gt,
            )
            class_ap[f"AP{iou}"] = ap
            aps_by_iou[iou].append(ap)
        results["per_class"].append(class_ap)

    for iou in iou_thresholds:
        vals = [x for x in aps_by_iou[iou] if x is not None]
        mean_ap = sum(vals) / len(vals) if vals else 0.0
        results[f"AP{iou}"] = mean_ap
        if iou == 0.5:
            results["AP50"] = mean_ap
        if iou == 0.75:
            results["AP75"] = mean_ap
    results["mAP"] = sum(results[f"AP{iou}"] for iou in iou_thresholds) / len(iou_thresholds) if iou_thresholds else 0.0

    # 整体 P/R：对所有类别汇总 TP/FP/FN 再算（简化：用 AP50 对应类的平均 P/R）
    all_prec = []
    all_rec = []
    for c in range(num_classes):
        pred_list = per_class_pred[c]
        gt_list = per_class_gt[c]
        num_gt = sum(g.size(0) for g in gt_list)
        all_p_boxes = _boxes_to_tensor([p[0] for p in pred_list])
        all_p_scores = torch.cat([p[1] for p in pred_list], dim=0) if pred_list else torch.zeros(0)
        all_g_boxes = _boxes_to_tensor(gt_list)
        _, prec, rec = _compute_ap_one_class(
            all_p_boxes, all_p_scores, all_g_boxes, 0.5, num_gt,
        )
        all_prec.append(prec)
        all_rec.append(rec)
    results["precision"] = sum(all_prec) / len(all_prec) if all_prec else 0.0
    results["recall"] = sum(all_rec) / len(all_rec) if all_rec else 0.0

    return results
