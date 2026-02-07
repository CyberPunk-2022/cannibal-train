"""
根据配置构建检测模型（统一接口）。
"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from .detector_torchvision import TorchVisionDetector, batch_to_torchvision_targets


def build_model(cfg: dict[str, Any], num_classes: int) -> nn.Module:
    """
    根据配置中的 model 段构建模型。
    cfg 需含 model.name，可选 model.image_size、model.pretrained_backbone 等。
    """
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("name", "retinanet")
    image_size = tuple(model_cfg.get("image_size", [640, 640]))
    pretrained = model_cfg.get("pretrained_backbone", True)
    if name == "retinanet":
        return TorchVisionDetector(
            num_classes=num_classes,
            image_size=image_size,
            pretrained_backbone=pretrained,
        )
    raise ValueError(f"Unknown model name: {name}")


__all__ = ["build_model", "batch_to_torchvision_targets"]
