"""
推理可视化路由：对指定任务的 best.pth 做一批推理，返回可视化图片。
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Query

from src.dashboard.core.eval_lock import check_can_start_eval, set_eval_in_progress
from src.dashboard.core.global_gpu_slot import release as gpu_release
from src.dashboard.core.global_gpu_slot import try_acquire as gpu_try_acquire
from src.evaluation import evaluate_checkpoint, draw_boxes_on_image
from src.evaluation.visualize import read_image_for_visualization

router = APIRouter(prefix="/api/inference", tags=["inference"])
logger = logging.getLogger(__name__)

_store = None
_root: Path = Path(".")
_manager = None


def init(store: Any, project_root: str | Path, manager: Any = None) -> None:
    global _store, _root, _manager
    _store = store
    _root = Path(project_root)
    _manager = manager


@router.get("/{task_id}")
def get_predictions(
    task_id: str,
    max_images: int = Query(8, ge=1, le=50),
    conf_threshold: float | None = Query(None, ge=0.0, le=1.0),
    max_predictions: int = Query(0, ge=0, le=300),
) -> dict[str, Any]:
    """返回 base64 编码的预测可视化图片列表。"""
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")

    ckpt = Path(task["output_dir"]) / "best.pth"
    if not ckpt.exists():
        ckpt = Path(task["output_dir"]) / "last.pth"
    if not ckpt.exists():
        raise HTTPException(404, "尚无可用的 checkpoint")

    check_can_start_eval(_store)
    if not gpu_try_acquire("inference"):
        raise HTTPException(409, "GPU 正被占用，请稍后再试")

    set_eval_in_progress(True)
    try:
        config = task["config"]
        train = config.get("train") or {}
        try:
            nw = int(train.get("num_workers", 8))
        except (TypeError, ValueError):
            nw = 8
        nw = max(0, min(nw, 64))
        metrics, preds, gts, image_paths = evaluate_checkpoint(
            config,
            str(ckpt),
            split="test",
            batch_size=4,
            num_workers=nw,
            return_predictions=True,
        )

        if conf_threshold is None:
            conf_threshold = metrics["operating_score_threshold"]
        class_names = list(config.get("class_names", []))
        results = []
        count = 0
        total_pred = 0
        shown_pred = 0
        skipped_images = 0

        for i, (pred, gt, img_path) in enumerate(zip(preds, gts, image_paths)):
            if count >= max_images:
                break

            # Apply the operating-point threshold only to visualization,
            # never to the AP computation performed by evaluate_checkpoint.
            scores = pred["scores"]
            keep = scores >= conf_threshold
            selected_indices = keep.nonzero(as_tuple=False).reshape(-1)
            selected_indices = selected_indices[scores[selected_indices].argsort(descending=True)]

            # Optional DISPLAY ONLY top-K, never NMS. 0 = show all eligible.
            if max_predictions:
                selected_indices = selected_indices[:max_predictions]

            display_pred = {
                "boxes": pred["boxes"][selected_indices],
                "labels": pred["labels"][selected_indices],
                "scores": pred["scores"][selected_indices],
            }

            if display_pred["boxes"].numel() == 0 and gt["boxes"].numel() == 0:
                continue

            try:
                img = read_image_for_visualization(img_path)
            except (OSError, ValueError, cv2.error):
                skipped_images += 1
                logger.warning("Inference visualization: image %d cannot be loaded from %r", i, img_path)
                continue

            rendered = draw_boxes_on_image(
                img,
                display_pred["boxes"],
                display_pred["labels"].tolist(),
                display_pred["scores"],
                gt["boxes"],
                gt["labels"].tolist(),
                class_names=class_names,
                thickness=1,
                max_labels=22,
            )
            ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                skipped_images += 1
                logger.warning("Failed encoding visualization image %d: %r", i, img_path)
                continue

            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            results.append(
                {
                    "image": b64,
                    "path": str(img_path),
                    "prediction_count": int(display_pred["boxes"].shape[0]),
                    "gt_count": int(gt["boxes"].shape[0]),
                }
            )
            count += 1
            total_pred += int(pred["boxes"].shape[0])
            shown_pred += int(display_pred["boxes"].shape[0])

        logger.info(
            "Inference visualization: conf=%.3f, topk=%d, images=%d, "
            "raw_candidates=%d, displayed_predictions=%d, skipped=%d",
            conf_threshold,
            max_predictions,
            count,
            total_pred,
            shown_pred,
            skipped_images,
        )
        if not results:
            raise ValueError(
                "没有可视化图片可返回。请检查数据集图像路径、LabelMe imageData "
                "以及该任务的 run_config.yaml。"
            )
        return {
            "images": results,
            "metrics": metrics,
            "visualization": {
                "conf_threshold": float(conf_threshold),
                "max_predictions": int(max_predictions),
                "nms_applied": False,
                "images_returned": count,
                "raw_candidates_in_rendered_images": total_pred,
                "displayed_predictions": shown_pred,
                "skipped_images": skipped_images,
            },
        }

    except Exception as e:
        raise HTTPException(500, f"推理失败: {e}")
    finally:
        set_eval_in_progress(False)
        gpu_release("inference")
        if _manager:
            _manager._start_next_queued()
