"""
推理可视化路由：对指定任务的 best.pth 做一批推理，返回可视化图片。
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from fastapi import APIRouter, HTTPException, Query

from src.dashboard.core.eval_lock import check_can_start_eval, set_eval_in_progress
from src.dashboard.core.global_gpu_slot import release as gpu_release
from src.dashboard.core.global_gpu_slot import try_acquire as gpu_try_acquire
from src.evaluation import evaluate_checkpoint
from src.utils import merge_config

router = APIRouter(prefix="/api/inference", tags=["inference"])

_store = None
_root: Path = Path(".")
_manager = None


def init(store: Any, project_root: str | Path, manager: Any = None) -> None:
    global _store, _root, _manager
    _store = store
    _root = Path(project_root)
    _manager = manager


@router.get("/{task_id}")
def get_predictions(task_id: str, max_images: int = Query(8, ge=1, le=50)) -> dict[str, Any]:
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
            config, str(ckpt), split="test",
            batch_size=4, num_workers=nw, return_predictions=True,
        )

        class_names = list(config.get("class_names", []))
        results = []
        count = 0
        for i, (pred, gt, img_path) in enumerate(zip(preds, gts, image_paths)):
            if pred["boxes"].numel() == 0 and gt["boxes"].numel() == 0:
                continue
            if count >= max_images:
                break

            img = _load_image(img_path, config)
            if img is None:
                continue

            h, w = img.shape[:2]
            for box, label, score in zip(
                pred["boxes"].numpy(), pred["labels"].numpy(), pred["scores"].numpy()
            ):
                x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
                lbl = class_names[label] if label < len(class_names) else str(label)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img, f"{lbl} {score:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            for box, label in zip(gt["boxes"].numpy(), gt["labels"].numpy()):
                x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
                lbl = class_names[label] if label < len(class_names) else str(label)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"GT:{lbl}", (x1, y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64 = base64.b64encode(buf.tobytes()).decode()
            results.append({"image": b64, "path": img_path})
            count += 1

        return {"images": results, "metrics": metrics}

    except Exception as e:
        raise HTTPException(500, f"推理失败: {e}")
    finally:
        set_eval_in_progress(False)
        gpu_release("inference")
        if _manager:
            _manager._start_next_queued()


def _load_image(img_path: str, config: dict) -> Any:
    """尝试从文件路径或 LabelMe JSON 中加载图片。"""
    p = Path(img_path)
    if p.suffix in (".jpg", ".png", ".bmp"):
        img = cv2.imread(str(p))
        if img is not None:
            return img

    json_path = p.with_suffix(".json") if p.suffix != ".json" else p
    if not json_path.exists():
        data_root = Path(config.get("data_root", "data"))
        images_dir = config.get("images_dir", "images")
        json_path = data_root / images_dir / (p.stem + ".json")

    if json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        if "imageData" in data and data["imageData"]:
            raw = base64.b64decode(data["imageData"])
            arr = np.frombuffer(raw, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    return None
