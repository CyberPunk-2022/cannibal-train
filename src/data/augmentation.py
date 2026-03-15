"""
目标检测数据增强：同时变换图像与归一化 bbox。
所有增强均操作 PIL Image + 归一化 [0,1] xyxy boxes，保证图像-框同步。
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


class DetectionAugment:
    """组合多种检测增强策略，训练时使用。"""

    def __init__(
        self,
        horizontal_flip: float = 0.5,
        vertical_flip: float = 0.3,
        color_jitter: bool = True,
        blur_prob: float = 0.1,
        brightness_range: tuple[float, float] = (0.7, 1.3),
        contrast_range: tuple[float, float] = (0.7, 1.3),
        saturation_range: tuple[float, float] = (0.7, 1.3),
    ) -> None:
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.color_jitter = color_jitter
        self.blur_prob = blur_prob
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range

    def __call__(
        self, img: Image.Image, boxes: np.ndarray
    ) -> tuple[Image.Image, np.ndarray]:
        """
        img: PIL Image
        boxes: shape (N, 4)，归一化 xyxy [0,1]
        返回增强后的 (img, boxes)。
        """
        if len(boxes) == 0:
            if self.color_jitter:
                img = self._apply_color_jitter(img)
            return img, boxes

        if random.random() < self.horizontal_flip:
            img, boxes = _hflip(img, boxes)

        if random.random() < self.vertical_flip:
            img, boxes = _vflip(img, boxes)

        if self.color_jitter:
            img = self._apply_color_jitter(img)

        if random.random() < self.blur_prob:
            radius = random.uniform(0.5, 1.5)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        boxes = np.clip(boxes, 0.0, 1.0)
        return img, boxes

    def _apply_color_jitter(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.8:
            factor = random.uniform(*self.brightness_range)
            img = ImageEnhance.Brightness(img).enhance(factor)
        if random.random() < 0.8:
            factor = random.uniform(*self.contrast_range)
            img = ImageEnhance.Contrast(img).enhance(factor)
        if random.random() < 0.8:
            factor = random.uniform(*self.saturation_range)
            img = ImageEnhance.Color(img).enhance(factor)
        return img


def _hflip(img: Image.Image, boxes: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    img = img.transpose(Image.FLIP_LEFT_RIGHT)
    boxes = boxes.copy()
    x1 = boxes[:, 0].copy()
    x2 = boxes[:, 2].copy()
    boxes[:, 0] = 1.0 - x2
    boxes[:, 2] = 1.0 - x1
    return img, boxes


def _vflip(img: Image.Image, boxes: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    boxes = boxes.copy()
    y1 = boxes[:, 1].copy()
    y2 = boxes[:, 3].copy()
    boxes[:, 1] = 1.0 - y2
    boxes[:, 3] = 1.0 - y1
    return img, boxes
