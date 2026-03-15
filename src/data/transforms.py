"""
简易图像变换：resize、ToTensor、归一化；暂不做复杂增强，保证 bbox 与图像同步。
"""
from __future__ import annotations

import torch
from torchvision import transforms as T

from PIL import Image
import numpy as np


def _to_tensor(
    img: Image.Image | np.ndarray,
) -> torch.Tensor:
    """PIL/ndarray -> tensor [C,H,W]，值域 [0, 1]。
    不做 ImageNet mean/std 归一化——torchvision 检测模型内部的 GeneralizedRCNNTransform 会自行处理。
    """
    if isinstance(img, Image.Image):
        img = np.array(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img


class ToTensor:
    """可 pickle 的变换：PIL/ndarray -> tensor [0,1]，供 Windows 多进程 DataLoader 使用。
    不做 mean/std 归一化，交给 torchvision 检测模型内部 transform 处理。
    """

    def __call__(
        self,
        img: Image.Image | np.ndarray,
    ) -> torch.Tensor:
        return _to_tensor(img)


def get_eval_transforms(
    size: tuple[int, int] = (640, 640),
) -> T.Compose:
    """验证/测试：Resize -> ToTensor [0,1]。bbox 为归一化坐标，resize 不改变 bbox。
    ImageNet mean/std 归一化由 torchvision 检测模型内部 GeneralizedRCNNTransform 处理。
    """
    return T.Compose([
        T.Resize(size),
        ToTensor(),
    ])


def get_train_transforms(
    size: tuple[int, int] = (640, 640),
) -> T.Compose:
    """训练：当前与 eval 一致，仅 Resize + ToTensor；后续可加翻转等并同步变换 bbox。"""
    return get_eval_transforms(size=size)
