"""
根据配置构建检测模型（统一接口）。

支持的模型名称：
  torchvision 系：retinanet, fcos
  ultralytics 系：yolov8n / yolov8s / yolov8m / yolov8l / rtdetr-l / rtdetr-x
"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from .detector_torchvision import TorchVisionDetector, batch_to_torchvision_targets

_TORCHVISION_MODELS = {"retinanet", "fcos"}
_ULTRALYTICS_MODELS = {"yolov8n", "yolov8s", "yolov8m", "yolov8l", "rtdetr-l", "rtdetr-x"}


def build_model(cfg: dict[str, Any], num_classes: int) -> nn.Module:
    """
    根据配置中的 model 段构建模型。
    cfg 需含 model.name，可选 model.image_size、model.pretrained_backbone 等。
    """
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("name", "retinanet")
    image_size = tuple(model_cfg.get("image_size", [640, 640]))
    pretrained = model_cfg.get("pretrained_backbone", True)

    if name in _TORCHVISION_MODELS:
        return TorchVisionDetector(
            num_classes=num_classes,
            image_size=image_size,
            model_name=name,
            pretrained_backbone=pretrained,
        )

    if name in _ULTRALYTICS_MODELS:
        from .detector_ultralytics import UltralyticsDetector
        return UltralyticsDetector(
            num_classes=num_classes,
            image_size=image_size,
            model_name=name,
            pretrained=pretrained,
        )

    raise ValueError(
        f"Unknown model name: {name}. "
        f"Available: {sorted(_TORCHVISION_MODELS | _ULTRALYTICS_MODELS)}"
    )


__all__ = ["build_model", "batch_to_torchvision_targets"]
