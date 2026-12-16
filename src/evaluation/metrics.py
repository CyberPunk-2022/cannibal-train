"""Detection AP and fixed-operating-point Precision/Recall.

Input boxes: per-image xyxy, predictions and GT in the SAME coordinate system.
Labels: 0-based class IDs. AP is based on confidence-ranked predictions, while
Precision/Recall is measured at a separate, explicit operating confidence threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torchvision.ops import box_iou


def _ap_101(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float:
    """101-point interpolated average precision, including recall endpoints."""
    if num_gt == 0 or len(tp) == 0:
        return 0.0
    cumulative_tp = np.cumsum(tp, dtype=np.float64)
    cumulative_fp = np.cumsum(fp, dtype=np.float64)
    recall = cumulative_tp / float(num_gt)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.linspace(0.0, 1.0, 101)
    return float(np.mean([precision[recall >= r].max() for r in levels]))


def _match_one_class(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    class_id: int,
    iou_threshold: float,
    score_threshold: float,
) -> tuple[float, int, int, int]:
    """One-to-one matching inside each image, globally ordered by confidence.

    Returns (AP, TP, FP, GT count). FP is counted even when class has no GT.
    """
    gt_data = []
    candidates = []
    gt_count = 0

    for image_index, (pred, gt) in enumerate(zip(preds, gts)):
        g_labels = torch.as_tensor(gt["labels"], dtype=torch.int64).reshape(-1).cpu()
        g_boxes = torch.as_tensor(gt["boxes"], dtype=torch.float32).reshape(-1, 4).cpu()
        p_labels = torch.as_tensor(pred["labels"], dtype=torch.int64).reshape(-1).cpu()
        p_boxes = torch.as_tensor(pred["boxes"], dtype=torch.float32).reshape(-1, 4).cpu()
        p_scores = torch.as_tensor(pred["scores"], dtype=torch.float32).reshape(-1).cpu()

        g_class = g_boxes[g_labels == class_id]
        selected = (p_labels == class_id) & (p_scores >= score_threshold)
        gt_count += len(g_class)
        scores = p_scores[selected]
        overlaps = box_iou(p_boxes[selected], g_class).detach().numpy()
        gt_data.append(np.zeros(len(g_class), dtype=bool))
        candidates.extend((score, image_index, row) for score, row in zip(scores.tolist(), overlaps))

    candidates.sort(key=lambda item: item[0], reverse=True)
    tp = np.zeros(len(candidates), dtype=np.float64)
    fp = np.zeros(len(candidates), dtype=np.float64)

    for index, (_, image_index, overlap) in enumerate(candidates):
        matched = gt_data[image_index]
        if matched.all():
            fp[index] = 1.0
            continue
        overlap[matched] = -1.0
        gt_index = overlap.argmax()
        if overlap[gt_index] >= iou_threshold:
            tp[index] = 1.0
            matched[gt_index] = True
        else:
            fp[index] = 1.0

    return _ap_101(tp, fp, gt_count), int(tp.sum()), int(fp.sum()), gt_count


def compute_detection_metrics(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    num_classes: int,
    iou_thresholds: list[float] | None = None,
    class_names: list[str] | None = None,
    *,
    operating_score_threshold: float = 0.25,
    operating_iou_threshold: float = 0.50,
    ap_score_threshold: float = 0.001,
) -> dict[str, Any]:
    """Compute macro AP and micro operating-point Precision/Recall.

    AP: 101-point interpolated AP per class, then macro-average classes with GT.
        Default mAP = mean AP over IoU 0.50:0.95, step 0.05.
    P/R: micro TP/(TP+FP) and TP/(TP+FN), at operating_score_threshold and
        operating_iou_threshold; false positives count even for GT-absent classes.
    """
    if len(preds) != len(gts):
        raise ValueError(f"Prediction/GT image count differs: {len(preds)} vs {len(gts)}")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names length must match num_classes")
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    if len(set(iou_thresholds)) != len(iou_thresholds):
        raise ValueError("Duplicate IoU thresholds")
    if not iou_thresholds or any(not 0 < float(x) <= 1 for x in iou_thresholds):
        raise ValueError("iou_thresholds must be nonempty with values in (0, 1]")
    iou_thresholds = [float(x) for x in iou_thresholds]
    if not (
        0 <= ap_score_threshold <= 1
        and 0 <= operating_score_threshold <= 1
        and 0 < operating_iou_threshold <= 1
    ):
        raise ValueError("Score thresholds must be in [0,1] and IoU in (0,1]")
    if operating_score_threshold < ap_score_threshold:
        raise ValueError(
            "operating_score_threshold must be >= ap_score_threshold, "
            "otherwise the inference-stage filter discards needed candidates"
        )

    for group_name, rows in (("Prediction", preds), ("GT", gts)):
        for image_index, row in enumerate(rows):
            labels = torch.as_tensor(row["labels"], dtype=torch.int64).reshape(-1)
            boxes = torch.as_tensor(row["boxes"], dtype=torch.float32).reshape(-1, 4)
            if boxes.size(0) != labels.numel():
                raise ValueError(f"{group_name} image {image_index}: boxes/labels count differs")
            if labels.numel() and ((labels < 0).any() or (labels >= num_classes).any()):
                raise ValueError(
                    f"{group_name} image {image_index}: invalid class labels {labels.unique().tolist()}"
                )
            if not torch.isfinite(boxes).all():
                raise ValueError(f"{group_name} image {image_index}: non-finite boxes")
            if group_name == "Prediction":
                scores = torch.as_tensor(row["scores"], dtype=torch.float32).reshape(-1)
                if scores.numel() != labels.numel() or not torch.isfinite(scores).all():
                    raise ValueError(f"Prediction image {image_index}: invalid scores")

    per_class: list[dict[str, Any]] = []
    average_by_iou = {t: [] for t in iou_thresholds}
    num_classes_with_gt = 0

    for class_id in range(num_classes):
        class_result = {"class": class_names[class_id]}
        for iou in iou_thresholds:
            ap, _, _, num_gt = _match_one_class(preds, gts, class_id, iou, ap_score_threshold)
            class_result[f"AP{iou}"] = ap if num_gt else None
            if num_gt:
                average_by_iou[iou].append(ap)
            if abs(iou - 0.50) < 1e-9:
                class_result["num_gt"] = num_gt
        # Also ensure num_gt exists for custom IoU lists without 0.50
        if "num_gt" not in class_result:
            class_result["num_gt"] = sum(
                int((torch.as_tensor(gt["labels"]) == class_id).sum()) for gt in gts
            )
        if class_result["num_gt"]:
            num_classes_with_gt += 1
        per_class.append(class_result)

    # Separate pass at ONE operating threshold; never reuse AP's final precision.
    tp_sum = fp_sum = gt_sum = 0
    for class_id in range(num_classes):
        _, tp, fp, gt_count = _match_one_class(
            preds,
            gts,
            class_id,
            operating_iou_threshold,
            operating_score_threshold,
        )
        per_class[class_id].update(tp=tp, fp=fp, fn=gt_count - tp)
        tp_sum += tp
        fp_sum += fp
        gt_sum += gt_count
    fn_sum = gt_sum - tp_sum

    output: dict[str, Any] = {
        "metrics_version": 2,
        "per_class": per_class,
        "num_classes_with_gt": num_classes_with_gt,
        "ap_score_threshold": float(ap_score_threshold),
        "operating_score_threshold": float(operating_score_threshold),
        "operating_iou_threshold": float(operating_iou_threshold),
        "iou_thresholds": iou_thresholds,
        "tp": int(tp_sum),
        "fp": int(fp_sum),
        "fn": int(fn_sum),
        "precision": tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0,
        "recall": tp_sum / gt_sum if gt_sum else 0.0,
    }
    for iou, values in average_by_iou.items():
        output[f"AP{iou}"] = float(np.mean(values)) if values else 0.0
    output["AP50"] = output.get("AP0.5", 0.0)
    output["AP75"] = output.get("AP0.75", 0.0)
    output["mAP"] = float(np.mean([output[f"AP{iou}"] for iou in iou_thresholds]))
    return output
