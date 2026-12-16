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
    score_threshold: float = 0.001,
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
            if len(out) != len(images):
                raise ValueError("Detector must return one prediction per image")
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
                image_path = paths_batch[i] if i < len(paths_batch) else ""
                # LabelMe imageData samples can have image_path="" even though
                # the source annotation JSON contains the embedded image.
                if not image_path:
                    dataset = loader.dataset
                    sample_index = len(image_paths)
                    if (
                        hasattr(dataset, "samples")
                        and hasattr(dataset, "data_root")
                        and sample_index < len(dataset.samples)
                    ):
                        rel = str(dataset.samples[sample_index])
                        if not rel.endswith(".json"):
                            rel += ".json"
                        image_path = str(Path(dataset.data_root) / rel)
                image_paths.append(str(image_path) if image_path else "")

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
    score_threshold: float | None = None,
    iou_thresholds: list[float] | None = None,
    operating_score_threshold: float | None = None,
    operating_iou_threshold: float | None = None,
    return_predictions: bool = False,
    progress_file: Any = None,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    加载配置与 checkpoint，在指定 split 上评估，返回指标字典。
    若 return_predictions=True，返回 (metrics, preds, gts, image_paths)。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = list(config.get("class_names") or [])
    num_classes = len(class_names)
    if not class_names or len(set(class_names)) != num_classes:
        raise ValueError("class_names must be non-empty and unique")
    logger.info("Evaluation configuration: %d classes: %s", num_classes, class_names)
    eval_cfg = config.get("eval") or {}
    # Two independent thresholds: low floor for AP curves, separate deployment P/R.
    score_threshold = float(
        score_threshold if score_threshold is not None
        else eval_cfg.get("ap_score_threshold", 0.001)
    )
    operating_score_threshold = float(
        operating_score_threshold if operating_score_threshold is not None
        else eval_cfg.get("operating_score_threshold", eval_cfg.get("score_threshold", max(0.25, score_threshold)))
    )
    operating_iou_threshold = float(
        operating_iou_threshold if operating_iou_threshold is not None
        else eval_cfg.get("operating_iou_threshold", 0.50)
    )
    if not 0 <= score_threshold <= 1 or not 0 <= operating_score_threshold <= 1 or not 0 < operating_iou_threshold <= 1:
        raise ValueError("Invalid evaluation threshold")
    if operating_score_threshold < score_threshold:
        raise ValueError(
            f"operating_score_threshold={operating_score_threshold} must be "
            f">= AP score_threshold={score_threshold}"
        )
    logger.info(
        "AP confidence floor=%.4f; P/R confidence threshold=%.4f; P/R IoU=%.2f",
        score_threshold, operating_score_threshold, operating_iou_threshold,
    )
    model_cfg = config.get("model", {})
    image_size = tuple(model_cfg.get("image_size", [640, 640]))

    # Torchvision selects its normalization layers based on pretrained_backbone.
    # Ultralytics can build directly from YAML when a full checkpoint is available.
    if model_cfg.get("name", "retinanet") not in ("retinanet", "fcos"):
        model_cfg = {**model_cfg, "pretrained_backbone": False}
    model = build_model({**config, "model": model_cfg}, num_classes=num_classes)
    if hasattr(model, "conf_thres"):
        model.conf_thres = score_threshold
    if hasattr(getattr(model, "_model", None), "score_thresh"):
        model._model.score_thresh = score_threshold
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
        iou_thresholds=iou_thresholds,
        class_names=class_names,
        ap_score_threshold=score_threshold,
        operating_score_threshold=operating_score_threshold,
        operating_iou_threshold=operating_iou_threshold,
    )
    if return_predictions:
        return metrics, preds, gts, image_paths
    return metrics
