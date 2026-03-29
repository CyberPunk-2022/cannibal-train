"""
TorchVision 目标检测模型封装：统一接口（训练 loss_dict / 推理 list[dict]）。
支持 RetinaNet、FCOS 等 torchvision.models.detection 中的模型。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models.detection import retinanet_resnet50_fpn, fcos_resnet50_fpn
from torchvision.models import ResNet50_Weights

_FACTORY = {
    "retinanet": retinanet_resnet50_fpn,
    "fcos": fcos_resnet50_fpn,
}


class TorchVisionDetector(nn.Module):
    """
    封装 torchvision detection 模型，统一接口：
    - 训练：forward(images, targets) -> loss_dict
    - 推理：forward(images) -> list[dict]，每 dict 含 boxes (xyxy pixel)、scores、labels (0-indexed)
    """

    model_name: str
    num_classes: int
    image_size: tuple[int, int]
    _model: nn.Module

    def __init__(
        self,
        num_classes: int,
        image_size: tuple[int, int] = (640, 640),
        *,
        model_name: str = "retinanet",
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.image_size = image_size

        factory = _FACTORY.get(model_name)
        if factory is None:
            raise ValueError(
                f"Unsupported torchvision model: {model_name}. "
                f"Available: {list(_FACTORY.keys())}"
            )

        weights_backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        # 与 DataLoader 的 image_size 对齐；否则默认 min_size=800、max_size=1333 会在内部放大输入，
        # 锚点数量上升，torchvision FCOS 的 GT–anchor 匹配为 O(N_anchor×N_gt)，会显著慢于 RetinaNet/YOLO。
        h, w = image_size[0], image_size[1]
        self._model = factory(
            num_classes=num_classes,
            weights_backbone=weights_backbone,
            min_size=min(h, w),
            max_size=max(h, w),
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor] | list[dict[str, Any]]:
        """
        images: (B, C, H, W)
        targets: 若提供则为训练，每项 {"boxes": (N,4) pixel xyxy, "labels": (N,) 1-indexed}
        """
        # torchvision 要求 list of (C,H,W)
        image_list = [images[i] for i in range(images.size(0))]
        if targets is not None:
            # RetinaNet 的 classification_head 用 targets["labels"] 直接当类别维度下标，要求 0-indexed；
            # 此处把 1-indexed 转为 0-indexed并限制在 [0, num_classes-1]，避免 index out of bounds。
            n = self.num_classes
            targets_0idx = []
            for t in targets:
                labels_0 = (t["labels"].to(torch.int64) - 1).clamp(min=0, max=max(0, n - 1))
                targets_0idx.append({"boxes": t["boxes"], "labels": labels_0})
            loss_dict = self._model(image_list, targets_0idx)
            return loss_dict
        out = self._model(image_list)
        result: list[dict[str, Any]] = []
        for d in out:
            boxes = d["boxes"]
            scores = d["scores"]
            # 内部模型训练时用的是 0-indexed labels，推理输出也是 0-indexed，无需再减 1
            labels = d["labels"].to(torch.int64)
            result.append({"boxes": boxes, "scores": scores, "labels": labels})
        return result


def batch_to_torchvision_targets(
    images: torch.Tensor,
    boxes: list[torch.Tensor],
    labels: list[torch.Tensor],
    image_size: tuple[int, int],
    device: torch.device,
    *,
    num_classes: int | None = None,
) -> list[dict[str, torch.Tensor]]:
    """
    将 DataLoader 的 batch（归一化 0~1 的 boxes，0-indexed labels）转为
    torchvision 所需 target 列表（pixel xyxy，1-indexed labels）。
    num_classes：若提供则把 labels 限制在 [1, num_classes]，避免分类头索引越界。
    会过滤掉宽高<=0 的退化 box，避免 torchvision transform 中 resize_boxes 触发 CUDA 错误。
    """
    h, w = image_size[0], image_size[1]
    scale = torch.tensor([w, h, w, h], dtype=torch.float32, device=device)
    max_label = num_classes if num_classes is not None else 999
    targets = []
    for b_boxes, b_labels in zip(boxes, labels):
        if b_boxes.numel() == 0:
            targets.append({
                "boxes": torch.zeros(0, 4, device=device, dtype=torch.float32),
                "labels": torch.zeros(0, dtype=torch.int64, device=device),
            })
            continue
        # 归一化 -> 像素
        boxes_pixel = (b_boxes.to(device) * scale.unsqueeze(0)).clamp(min=0)
        labels_1 = (b_labels.to(device).long() + 1).clamp(min=1, max=max_label)
        # 过滤退化 box：宽或高 <= 0（避免 resize_boxes 除零/非法访问）
        x1, y1, x2, y2 = boxes_pixel.unbind(dim=1)
        valid = (x2 > x1) & (y2 > y1)
        if valid.any():
            boxes_pixel = boxes_pixel[valid]
            labels_1 = labels_1[valid]
            targets.append({"boxes": boxes_pixel, "labels": labels_1})
        else:
            targets.append({
                "boxes": torch.zeros(0, 4, device=device, dtype=torch.float32),
                "labels": torch.zeros(0, dtype=torch.int64, device=device),
            })
    return targets
