"""
评估流程：加载 checkpoint、在指定 split 上推理、汇总预测与 GT、计算指标。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import build_dataloader
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.utils import get_logger
from .metrics import compute_detection_metrics

logger = get_logger(__name__)


def run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    image_size: tuple[int, int],
    num_classes: int,
    class_names: list[str],
    *,
    score_threshold: float = 0.5,
    progress_file: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    在 loader 上跑推理，收集每张图的预测与 GT（归一化 0~1 的 boxes，0-indexed labels）。
    返回 (preds, gts, image_paths)，前两者为 list 长度=总图数，image_paths 为每图路径。
    torchvision 检测模型 postprocess 已把框映射回输入尺寸，用 image_size 归一化即可。
    """
    model.eval()
    h, w = image_size[0], image_size[1]
    scale = torch.tensor([w, h, w, h], dtype=torch.float32, device=device)

    preds: list[dict[str, Any]] = []
    gts: list[dict[str, Any]] = []
    image_paths: list[str] = []
    _logged_input_stats = False

    with torch.no_grad():
        for batch in tqdm(
            loader,
            desc="Eval",
            unit="batch",
            file=progress_file,
            ascii=True,
            ncols=100,
            dynamic_ncols=False,
            bar_format="{desc}: {percentage:3.0f}%|{bar:40}| {n:4d}/{total:4d} [{elapsed}<{remaining}, {rate_fmt}]",
        ):
            images = batch["images"].to(device)
            if not _logged_input_stats:
                logger.info(
                    "Input tensor stats: shape=%s, min=%.4f, max=%.4f, mean=%.4f",
                    list(images.shape), images.min().item(), images.max().item(), images.mean().item(),
                )
                _logged_input_stats = True
            boxes_batch = batch["boxes"]
            labels_batch = batch["labels"]
            paths_batch = batch.get("image_paths", [""] * images.size(0))

            out = model(images)
            for i in range(images.size(0)):
                d = out[i]
                boxes = d["boxes"]
                scores = d["scores"]
                labels = d["labels"]
                if boxes.numel() > 0:
                    keep = scores >= score_threshold
                    boxes = boxes[keep]
                    scores = scores[keep]
                    labels = labels[keep]
                    boxes_norm = (boxes / scale.unsqueeze(0)).clamp(0.0, 1.0)
                else:
                    boxes_norm = boxes.cpu()
                    scores = scores.cpu()
                    labels = labels.cpu()
                preds.append({
                    "boxes": boxes_norm.cpu(),
                    "scores": scores.cpu(),
                    "labels": labels.cpu().long(),
                })

                b_boxes = boxes_batch[i]
                b_labels = labels_batch[i]
                gts.append({
                    "boxes": b_boxes,
                    "labels": b_labels.long(),
                })
                image_paths.append(paths_batch[i] if i < len(paths_batch) else "")

    # 诊断日志
    total_pred_boxes = sum(p["boxes"].numel() // 4 for p in preds)
    total_gt_boxes = sum(g["boxes"].numel() // 4 for g in gts)
    pred_labels_all = torch.cat([p["labels"] for p in preds if p["labels"].numel() > 0]) if total_pred_boxes > 0 else torch.tensor([])
    gt_labels_all = torch.cat([g["labels"] for g in gts if g["labels"].numel() > 0]) if total_gt_boxes > 0 else torch.tensor([])
    pred_scores_all = torch.cat([p["scores"] for p in preds if p["scores"].numel() > 0]) if total_pred_boxes > 0 else torch.tensor([])
    logger.info(
        "Eval diagnosis: %d images, %d pred boxes, %d gt boxes",
        len(preds), total_pred_boxes, total_gt_boxes,
    )
    if total_pred_boxes > 0:
        logger.info(
            "  Pred labels unique=%s, scores min=%.4f max=%.4f mean=%.4f",
            pred_labels_all.unique().tolist(),
            pred_scores_all.min().item(), pred_scores_all.max().item(), pred_scores_all.mean().item(),
        )
        sample_pred = next(p for p in preds if p["boxes"].numel() > 0)
        logger.info("  Sample pred box (normalized): %s", sample_pred["boxes"][0].tolist())
    else:
        logger.info("  NO predictions at all (score_threshold=%.4f)", score_threshold)
    if total_gt_boxes > 0:
        logger.info("  GT labels unique=%s", gt_labels_all.unique().tolist())
        sample_gt = next(g for g in gts if g["boxes"].numel() > 0)
        logger.info("  Sample GT box (normalized): %s", sample_gt["boxes"][0].tolist())
    else:
        logger.info("  NO ground truth boxes")
    logger.info("  Normalize scale: image_size=%s", image_size)

    return preds, gts, image_paths


def evaluate_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    split: str = "test",
    *,
    batch_size: int = 16,
    num_workers: int = 8,
    score_threshold: float = 0.5,
    iou_thresholds: list[float] | None = None,
    return_predictions: bool = False,
    progress_file: Any = None,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    加载配置与 checkpoint，在指定 split 上评估，返回指标字典。
    若 return_predictions=True，返回 (metrics, preds, gts, image_paths)。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = list(config.get("class_names", ["棉秆"]))
    num_classes = len(class_names)
    model_cfg = config.get("model", {})
    image_size = tuple(model_cfg.get("image_size", [640, 640]))

    model = build_model(config, num_classes=num_classes)
    load_checkpoint(checkpoint_path, model, device=device)
    model = model.to(device)

    loader = build_dataloader(
        config,
        split,
        is_train=False,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        pin_memory=False,
    )

    preds, gts, image_paths = run_evaluation(
        model,
        loader,
        device,
        image_size,
        num_classes,
        class_names,
        score_threshold=score_threshold,
        progress_file=progress_file,
    )

    metrics = compute_detection_metrics(
        preds,
        gts,
        num_classes,
        iou_thresholds=iou_thresholds or [0.5, 0.75],
        class_names=class_names,
    )
    if return_predictions:
        return metrics, preds, gts, image_paths
    return metrics
