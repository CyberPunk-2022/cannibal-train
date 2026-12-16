"""
RT-DETR + EMA 注意力的新模型封装。

放置位置建议：src/models/detector_rtdetr_ema.py
作用：保留原 RT-DETR baseline，不改 detector_ultralytics.py，仅通过新封装在指定层后插入 EMA 注意力。

关键修复：
Ultralytics 在 forward/predict 时会访问每一层的 m.f、m.i、m.type、m.np 等属性。
不能直接用 nn.Sequential(old_layer, EMAAttention) 替换原层，否则会报：
AttributeError: 'Sequential' object has no attribute 'f'
因此这里使用 UltralyticsLayerWithEMA 包装原层，并透传原层的元信息属性。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import torch
import torch.nn as nn

from .detector_ultralytics import UltralyticsDetector

logger = logging.getLogger(__name__)


class EMAAttention(nn.Module):
    """
    Efficient Multi-scale Attention for 2D feature maps.

    输入/输出形状保持一致：B, C, H, W -> B, C, H, W
    适合插入 RT-DETR 的 backbone/neck 特征层后，不改变检测头接口。
    """

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        groups = max(1, min(int(groups), int(channels)))
        while channels % groups != 0 and groups > 1:
            groups -= 1

        self.channels = int(channels)
        self.groups = int(groups)
        self.group_channels = self.channels // self.groups

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1x1 = nn.Conv2d(self.group_channels, self.group_channels, kernel_size=1, bias=True)
        self.conv3x3 = nn.Conv2d(
            self.group_channels, self.group_channels, kernel_size=3, padding=1, bias=True
        )
        self.gn = nn.GroupNorm(1, self.group_channels)
        self.softmax = nn.Softmax(dim=-1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c != self.channels:
            raise RuntimeError(f"EMAAttention expected {self.channels} channels, got {c}")

        group_x = x.reshape(b * self.groups, self.group_channels, h, w)

        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)

        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)

        attn_1 = self.softmax(self.avg_pool(x1).reshape(b * self.groups, 1, self.group_channels))
        value_1 = x2.reshape(b * self.groups, self.group_channels, h * w)
        attn_2 = self.softmax(self.avg_pool(x2).reshape(b * self.groups, 1, self.group_channels))
        value_2 = x1.reshape(b * self.groups, self.group_channels, h * w)

        weights = (torch.matmul(attn_1, value_1) + torch.matmul(attn_2, value_2)).reshape(
            b * self.groups, 1, h, w
        )
        out = group_x * weights.sigmoid()
        return out.reshape(b, c, h, w)


class UltralyticsLayerWithEMA(nn.Module):
    """
    包装 Ultralytics 的原始层，在其输出后接 EMAAttention。

    重点：必须保留原始层的 f/i/type/np 等属性，
    因为 ultralytics.nn.tasks.predict 会直接读取这些属性来完成图结构前向。
    """

    def __init__(self, original: nn.Module, attention: nn.Module) -> None:
        super().__init__()
        self.original = original
        self.attention = attention

        # 透传 Ultralytics 解析模型时写入的关键属性。
        for attr in ("i", "f", "type", "np"):
            if hasattr(original, attr):
                setattr(self, attr, getattr(original, attr))

        # 有些模块可能还会带这些辅助属性，保留更稳。
        for attr in ("save", "stride"):
            if hasattr(original, attr):
                setattr(self, attr, getattr(original, attr))

    def forward(self, x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> Any:
        y = self.original(x)
        # EMA 只处理 4D feature map。若某层输出为 list/tuple/dict，保持原样，避免破坏 RT-DETR 结构。
        if isinstance(y, torch.Tensor) and y.dim() == 4:
            return self.attention(y)
        return y


class RTDETREmaDetector(UltralyticsDetector):
    """
    RT-DETR + EMA 注意力封装。

    统一接口与 baseline UltralyticsDetector 完全一致：
    - train: model(images, targets) -> dict[str, Tensor]
    - eval : model(images) -> list[dict]

    参数：
    - model_name: 原始 RT-DETR 名称，例如 rtdetr-l / rtdetr-x
    - ema_layers: 在 ultralytics 的 model.model 中需要插入 EMA 的层索引
    - ema_groups: EMA 分组数，默认 8
    """

    def __init__(
        self,
        num_classes: int,
        image_size: tuple[int, int] = (640, 640),
        *,
        model_name: str = "rtdetr-l",
        pretrained: bool = True,
        ema_layers: Iterable[int] = (3, 5),
        ema_groups: int = 8,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            image_size=image_size,
            model_name=model_name,
            pretrained=pretrained,
        )
        if "rtdetr" not in model_name.lower():
            raise ValueError(
                "RTDETREmaDetector only supports RT-DETR models, e.g. rtdetr-l/rtdetr-x"
            )

        self.ema_layers = tuple(int(i) for i in ema_layers)
        self.ema_groups = int(ema_groups)
        self._inject_ema_attention()

    def _inject_ema_attention(self) -> None:
        layers = getattr(self._model, "model", None)
        if layers is None:
            raise RuntimeError("Cannot find ultralytics model.model for EMA injection")

        for idx in self.ema_layers:
            if idx < 0 or idx >= len(layers):
                logger.warning("Skip EMA layer %s: index out of range", idx)
                continue

            old_layer = layers[idx]
            channels = _infer_out_channels(old_layer)
            if channels is None:
                logger.warning(
                    "Skip EMA layer %s: cannot infer output channels from %s",
                    idx,
                    old_layer.__class__.__name__,
                )
                continue

            wrapped = UltralyticsLayerWithEMA(
                original=old_layer,
                attention=EMAAttention(channels, groups=self.ema_groups),
            )
            layers[idx] = wrapped
            logger.info(
                "Inserted EMAAttention after RT-DETR layer %s, channels=%s, groups=%s",
                idx,
                channels,
                wrapped.attention.groups,
            )


def _infer_out_channels(module: nn.Module) -> int | None:
    """尽量从 Ultralytics 模块中推断输出通道数。"""
    for attr in ("c2", "out_channels", "ch"):
        value = getattr(module, attr, None)
        if isinstance(value, int):
            return int(value)

    for attr in ("cv3", "conv", "cv2", "cv1"):
        child = getattr(module, attr, None)
        channels = _infer_out_channels_from_child(child)
        if channels is not None:
            return channels

    for child in reversed(list(module.modules())):
        if child is module:
            continue
        channels = _infer_out_channels_from_child(child)
        if channels is not None:
            return channels

    return None


def _infer_out_channels_from_child(child: Any) -> int | None:
    if child is None:
        return None
    if isinstance(child, nn.Conv2d):
        return int(child.out_channels)
    conv = getattr(child, "conv", None)
    if isinstance(conv, nn.Conv2d):
        return int(conv.out_channels)
    out_channels = getattr(child, "out_channels", None)
    if isinstance(out_channels, int):
        return int(out_channels)
    return None
