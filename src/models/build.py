"""
根据配置构建检测模型（统一接口）。

支持的模型名称：
  RT-DETR 扩展见 configs/models/rtdetr_*.yaml
  torchvision 系：retinanet, fcos
  ultralytics 系：yolov8n / yolov8s / yolov8m / yolov8l / rtdetr-l / rtdetr-x
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .detector_torchvision import TorchVisionDetector, batch_to_torchvision_targets

_TORCHVISION_MODELS = {"retinanet", "fcos"}
_ULTRALYTICS_MODELS = {"yolov8n", "yolov8s", "yolov8m", "yolov8l", "rtdetr-l", "rtdetr-x"}


_FUSION_MODELS = {
    "rtdetr_p2_dysample_bifpn": "rtdetr-p2-dysample-bifpn.yaml",
    "rtdetr_dysample_bifpn": "rtdetr-dysample-bifpn.yaml",
    "rtdetr_dysample_bifpn_ema": "rtdetr-dysample-bifpn.yaml",
    "rtdetr_dysample_bifpn_sum_ema": "rtdetr-dysample-bifpn-sum.yaml",
    "rtdetr_dsconv_nwd": "rtdetr-dysample-bifpn-sum.yaml",
    "rtdetr_dsconv_nwd_spd": "rtdetr-dysample-bifpn-sum.yaml",
}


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

    if name == "rtdetr_ema":
        from .detector_rtdetr_ema import RTDETREmaDetector

        return RTDETREmaDetector(
            num_classes=num_classes,
            image_size=image_size,
            model_name=model_cfg.get("base_model_name", "rtdetr-l"),
            pretrained=pretrained,
            ema_layers=model_cfg.get("ema_layers", [3, 5]),
            ema_groups=model_cfg.get("ema_groups", 8),
        )

    if name in _FUSION_MODELS:
        from .detector_rtdetr_dysample_bifpn import RTDETRDySampleBiFPNDetector
        from .detector_rtdetr_dysample_bifpn_ema import RTDETRDySampleBiFPNEMADetector
        from .detector_rtdetr_bifpn_sum_ema import RTDETRBiFPNSumEMADetector
        from .detector_rtdetr_dsconv_nwd import RTDETRDSConvNWDDetector
        from .detector_rtdetr_dsconv_nwd_spd import RTDETRDSConvNWDSPDDetector

        # The P2 variant shares the target and inference adapters. Its YAML
        # supplies the extra feature level and the four-input decoder.
        factory = {
            "rtdetr_p2_dysample_bifpn": RTDETRDySampleBiFPNDetector,
            "rtdetr_dysample_bifpn": RTDETRDySampleBiFPNDetector,
            "rtdetr_dysample_bifpn_ema": RTDETRDySampleBiFPNEMADetector,
            "rtdetr_dysample_bifpn_sum_ema": RTDETRBiFPNSumEMADetector,
            "rtdetr_dsconv_nwd": RTDETRDSConvNWDDetector,
            "rtdetr_dsconv_nwd_spd": RTDETRDSConvNWDSPDDetector,
        }[name]
        options = {
            "pretrained_from": model_cfg.get("pretrained_from", "rtdetr-l"),
            "model_yaml": model_cfg.get(
                "ultralytics_yaml", "src/models/ultralytics_yamls/" + _FUSION_MODELS[name]
            ),
            "conf_thres": float(model_cfg.get("conf_thres", 0.05)),
        }
        if issubclass(factory, RTDETRDySampleBiFPNEMADetector):
            defaults = [] if issubclass(factory, RTDETRDSConvNWDDetector) else [22, 26, 30]
            options.update(
                ema_layers=model_cfg.get("ema_layers", defaults),
                ema_groups=model_cfg.get("ema_groups", 8),
            )
        if issubclass(factory, RTDETRBiFPNSumEMADetector):
            options.update(
                fusion_sum=model_cfg.get("fusion_sum", True),
                transfer_policy=model_cfg.get("transfer_policy", "backbone_only"),
            )
        if issubclass(factory, RTDETRDSConvNWDDetector):
            keys = (
                "dsconv_enabled",
                "dsconv_layer",
                "dsconv_channels",
                "dsconv_kernel",
                "dsconv_scope",
                "dsconv_residual_init",
                "nwd_weight",
                "nwd_constant",
            )
            options.update({key: model_cfg[key] for key in keys if key in model_cfg})
        if factory is RTDETRDSConvNWDSPDDetector:
            options.update(
                spd_layers=model_cfg.get("spd_layers", [23, 27]),
                spd_kernel=model_cfg.get("spd_kernel", 3),
            )
        return factory(
            num_classes=num_classes, image_size=image_size, pretrained=pretrained, **options
        )

    available = _TORCHVISION_MODELS | _ULTRALYTICS_MODELS | set(_FUSION_MODELS) | {"rtdetr_ema"}
    raise ValueError(f"Unknown model name: {name}. Available: {sorted(available)}")


__all__ = ["build_model", "batch_to_torchvision_targets"]
