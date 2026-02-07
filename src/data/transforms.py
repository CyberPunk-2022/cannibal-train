"""
简易图像变换：resize、ToTensor、归一化；暂不做复杂增强，保证 bbox 与图像同步。
"""
from __future__ import annotations

from typing import Any

import torch
from torchvision import transforms as T

from PIL import Image
import numpy as np


# 常用 ImageNet 归一化（可配置）
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def _to_tensor_and_normalize(
    img: Image.Image | np.ndarray,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> torch.Tensor:
    """PIL/ndarray -> tensor [C,H,W], 归一化到 [0,1] 再减均值除标准差。"""
    if isinstance(img, Image.Image):
        img = np.array(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    img = (img - mean_t) / std_t
    return img


class ToTensorAndNormalize:
    """可 pickle 的变换：PIL/ndarray -> tensor 并归一化，供 Windows 多进程 DataLoader 使用。"""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __init__(
        self,
        mean: tuple[float, ...] = DEFAULT_MEAN,
        std: tuple[float, ...] = DEFAULT_STD,
    ) -> None:
        self.mean = mean
        self.std = std

    def __call__(
        self,
        img: Image.Image | np.ndarray,
    ) -> torch.Tensor:
        return _to_tensor_and_normalize(img, mean=self.mean, std=self.std)


def get_eval_transforms(
    size: tuple[int, int] = (640, 640),
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> T.Compose:
    """验证/测试：Resize -> ToTensor -> Normalize。bbox 为归一化坐标，resize 不改变 bbox。"""
    return T.Compose([
        T.Resize(size),
        ToTensorAndNormalize(mean=mean, std=std),
    ])


def get_train_transforms(
    size: tuple[int, int] = (640, 640),
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> T.Compose:
    """训练：当前与 eval 一致，仅 Resize + 归一化；后续可加翻转等并同步变换 bbox。"""
    return get_eval_transforms(size=size, mean=mean, std=std)
