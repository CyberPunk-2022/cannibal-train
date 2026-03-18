"""
根据配置构建 Dataset 与 DataLoader。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .dataset import CottonDataset
from .transforms import get_train_transforms, get_eval_transforms
from .augmentation import DetectionAugment


def _collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """检测任务：images 堆叠，boxes/labels 保持为 list（每图数量不同）。"""
    images = torch.stack([b["image"] for b in batch])
    boxes = [b["boxes"] for b in batch]
    labels = [b["labels"] for b in batch]
    num_boxes = [b["num_boxes"] for b in batch]
    image_paths = [b["image_path"] for b in batch]
    return {
        "images": images,
        "boxes": boxes,
        "labels": labels,
        "num_boxes": num_boxes,
        "image_paths": image_paths,
    }


def build_dataset(
    cfg: dict[str, Any],
    split: str,
    *,
    is_train: bool = True,
    image_size: tuple[int, int] = (640, 640),
) -> CottonDataset:
    """根据数据配置构建 CottonDataset。"""
    data_root = Path(cfg.get("data_root", "data")).resolve()
    split_dir = data_root / cfg.get("splits_dir", "splits")
    class_names = list(cfg.get("class_names", ["棉秆"]))
    transform = (
        get_train_transforms(size=image_size)
        if is_train
        else get_eval_transforms(size=image_size)
    )
    use_augment = is_train and cfg.get("train", {}).get("augment", True)
    augment = DetectionAugment() if use_augment else None

    return CottonDataset(
        data_root=data_root,
        split=split,
        class_names=class_names,
        split_dir=split_dir,
        transform=transform,
        augment=augment,
        normalize_bbox=True,
    )


def build_dataloader(
    cfg: dict[str, Any],
    split: str,
    *,
    is_train: bool = True,
    batch_size: int = 16,
    num_workers: int = 8,
    image_size: tuple[int, int] = (640, 640),
    pin_memory: bool = True,
) -> DataLoader[dict[str, Any]]:
    """构建 DataLoader；训练时 shuffle=True，验证/测试 shuffle=False。
    Windows 上 num_workers>0 易导致 DataLoader 子进程死锁、训练卡死，自动改为 0。
    """
    if sys.platform == "win32" and num_workers > 0:
        num_workers = 0
    dataset = build_dataset(cfg, split, is_train=is_train, image_size=image_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        collate_fn=_collate_fn,
        pin_memory=pin_memory,
        drop_last=is_train and len(dataset) >= batch_size,
    )
