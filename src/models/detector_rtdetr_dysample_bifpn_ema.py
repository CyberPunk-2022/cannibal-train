"""RT-DETR + DySample + BiFPN-style fusion + EMA attention.

This additive variant reuses the existing RT-DETR-DySample-BiFPN architecture
and inserts EMA after the three final fused feature outputs (P3/P4/P5),
immediately before RTDETRDecoder. Existing model variants remain unchanged.
"""

from __future__ import annotations

import logging
from typing import Iterable

from .detector_rtdetr_dysample_bifpn import RTDETRDySampleBiFPNDetector
from .detector_rtdetr_ema import EMAAttention, UltralyticsLayerWithEMA, _infer_out_channels

logger = logging.getLogger(__name__)


class RTDETRDySampleBiFPNEMADetector(RTDETRDySampleBiFPNDetector):
    """DySample+BiFPN RT-DETR detector with EMA on fused P3/P4/P5."""

    def __init__(
        self,
        num_classes: int,
        image_size: tuple[int, int] = (640, 640),
        *,
        model_yaml: str = "src/models/ultralytics_yamls/rtdetr-dysample-bifpn.yaml",
        pretrained: bool = True,
        pretrained_from: str = "rtdetr-l",
        conf_thres: float = 0.05,
        ema_layers: Iterable[int] = (22, 26, 30),
        ema_groups: int = 8,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            image_size=image_size,
            model_yaml=model_yaml,
            pretrained=pretrained,
            pretrained_from=pretrained_from,
            conf_thres=conf_thres,
        )
        self.ema_layers = tuple(dict.fromkeys(int(i) for i in ema_layers))
        self.ema_groups = int(ema_groups)
        if self.ema_groups < 1:
            raise ValueError(f"ema_groups must be >= 1, got {self.ema_groups}")
        self._inject_ema_attention()

    def _inject_ema_attention(self) -> None:
        layers = getattr(self._model, "model", None)
        if layers is None:
            raise RuntimeError("Cannot find ultralytics model.model for EMA injection")

        for idx in self.ema_layers:
            if idx < 0 or idx >= len(layers):
                raise IndexError(
                    f"EMA layer index {idx} is out of range for model with {len(layers)} layers"
                )
            old_layer = layers[idx]
            if isinstance(old_layer, UltralyticsLayerWithEMA):
                raise RuntimeError(f"EMA has already been injected at layer {idx}")

            channels = _infer_out_channels(old_layer)
            if channels is None:
                raise RuntimeError(
                    f"Cannot infer output channels for EMA layer {idx} "
                    f"({old_layer.__class__.__name__}); check ema_layers against the model YAML"
                )

            wrapped = UltralyticsLayerWithEMA(
                original=old_layer,
                attention=EMAAttention(channels, groups=self.ema_groups),
            )
            layers[idx] = wrapped
            logger.info(
                "Inserted EMAAttention after fused feature layer %s: channels=%s, groups=%s",
                idx,
                channels,
                wrapped.attention.groups,
            )


__all__ = ["RTDETRDySampleBiFPNEMADetector"]
