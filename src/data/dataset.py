"""
Cotton 异纤检测数据集：按划分列表加载，返回 image + targets（boxes, labels）。
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from .labelme_parser import load_labelme

logger = logging.getLogger(__name__)
_DEBUG_TRAIN = os.environ.get("COTTON_DEBUG_TRAIN", "").lower() in ("1", "true", "yes")


def _trace(msg: str) -> None:
    if _DEBUG_TRAIN:
        ts = time.strftime("%H:%M:%S", time.localtime())
        print(f"[TRACE] {ts} {msg}", file=sys.stderr, flush=True)


class CottonDataset(Dataset[dict[str, Any]]):
    """
    根据划分列表加载样本；__getitem__ 返回 image (C,H,W) 与 targets（boxes, labels）。
    boxes 为归一化 [0,1] 的 (N,4) xyxy；labels 为 (N,) long。
    """

    def __init__(
            self,
            data_root: str | Path,
            split: str,
            class_names: list[str],
            split_dir: str | Path,
            transform: Callable[[Image.Image], torch.Tensor] | None = None,
            augment: Callable[[Image.Image, np.ndarray], tuple[Image.Image, np.ndarray]] | None = None,
            normalize_bbox: bool = True,
    ) -> None:
        """
        split: "train" | "val" | "test"
        split_dir: 存放 train.txt / val.txt / test.txt 的目录（相对或绝对）
        """
        self.data_root = Path(data_root)
        self.split = split
        self.class_names = class_names
        self.split_dir = Path(split_dir)
        self.transform = transform
        self.augment = augment
        self.normalize_bbox = normalize_bbox

        list_file = self.split_dir / f"{split}.txt"
        if not list_file.exists():
            raise FileNotFoundError(
                f"Split list not found: {list_file}. Run scripts/generate_splits.py first."
            )
        with open(list_file, encoding="utf-8") as f:
            # 每行：相对 data_root 的 json 路径，或仅 stem（则用 annotations_dir 推断）
            self.samples = [line.strip() for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw_sample(self, index: int) -> dict[str, Any]:
        """加载单样本（无 transform/augment），供 Mosaic/Mixup 使用。"""
        _trace(f"dataset_load_raw {index}")
        rel_path = self.samples[index]
        if not rel_path.endswith(".json"):
            rel_path = f"{rel_path}.json"
        json_path = self.data_root / rel_path
        if not json_path.exists():
            raise FileNotFoundError(f"Annotation not found: {json_path}")
        ann = load_labelme(
            json_path,
            self.data_root,
            self.class_names,
            normalize_bbox=self.normalize_bbox,
        )
        if ann.get("image") is not None:
            img = ann["image"]
        else:
            img = Image.open(ann["image_path"]).convert("RGB")
        boxes = ann["boxes"]
        labels = ann["labels"]
        boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        return {"img": img, "boxes": boxes_arr, "labels": labels}

    def __getitem__(self, index: int) -> dict[str, Any]:
        _trace(f"dataset_getitem {index}")
        rel_path = self.samples[index]
        # 支持相对路径如 "images/xxx.json" 或 "xxx"（则需与 generate_splits 约定）
        if not rel_path.endswith(".json"):
            rel_path = f"{rel_path}.json"
        json_path = self.data_root / rel_path
        if not json_path.exists():
            raise FileNotFoundError(f"Annotation not found: {json_path}")

        ann = load_labelme(
            json_path,
            self.data_root,
            self.class_names,
            normalize_bbox=self.normalize_bbox,
        )
        # 优先使用 imageData 反序列化得到的图像，否则按路径读取
        if ann.get("image") is not None:
            img = ann["image"]
        else:
            img = Image.open(ann["image_path"]).convert("RGB")
        image_path = ann["image_path"]
        boxes = ann["boxes"]
        labels = ann["labels"]

        boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)

        if self.augment is not None:
            try:
                result = self.augment(
                    img, boxes_arr,
                    labels=labels,
                    dataset=self,
                    index=index,
                )
                if len(result) == 3:
                    img, boxes_arr, labels = result
                else:
                    img, boxes_arr = result
            except Exception as e:
                logger.warning("样本 %s augment 失败，跳过增强: %s", index, e)

        if self.transform is not None:
            img = self.transform(img)
        boxes_t = torch.from_numpy(boxes_arr).float() if boxes_arr.shape[0] > 0 else torch.zeros(0, 4)
        labels_t = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long)

        return {
            "image": img,
            "boxes": boxes_t,
            "labels": labels_t,
            "num_boxes": len(labels),
            "image_path": image_path,
        }
