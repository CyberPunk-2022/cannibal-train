"""
目标检测数据增强：同时变换图像与归一化 bbox。
所有增强均操作 PIL Image + 归一化 [0,1] xyxy boxes，保证图像-框同步。
支持按策略开关，配置格式：{"horizontal_flip": true, "vertical_flip": true, ...}
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# 策略 key 与默认启用状态（用于 from_config）
# mixup/mosaic 需加载多图，在 AugmentPipeline 中处理
DEFAULT_STRATEGIES: dict[str, bool] = {
    "horizontal_flip": True,
    "vertical_flip": True,
    "color_jitter": True,
    "blur": True,
    "random_crop": False,
    "cutout": False,
    "mixup": False,
    "mosaic": False,
}


def _parse_strategies(config: dict[str, Any] | bool | None) -> dict[str, bool]:
    """从配置解析各策略开关。config 为 True 时全开，False 时全关，dict 时按 key 覆盖。"""
    if config is True:
        return {k: True for k in DEFAULT_STRATEGIES}
    if config is False or config is None:
        return {k: False for k in DEFAULT_STRATEGIES}
    out = dict(DEFAULT_STRATEGIES)
    for k in DEFAULT_STRATEGIES:
        if k in config:
            out[k] = bool(config[k])
    return out


class DetectionAugment:
    """组合多种检测增强策略，训练时使用。支持按策略开关。"""

    def __init__(
        self,
        horizontal_flip: float = 0.5,
        vertical_flip: float = 0.3,
        color_jitter: bool = True,
        blur_prob: float = 0.1,
        random_crop_scale: tuple[float, float] = (0.8, 1.0),
        cutout_prob: float = 0.3,
        cutout_ratio: tuple[float, float] = (0.02, 0.15),
        brightness_range: tuple[float, float] = (0.7, 1.3),
        contrast_range: tuple[float, float] = (0.7, 1.3),
        saturation_range: tuple[float, float] = (0.7, 1.3),
        *,
        strategies: dict[str, bool] | None = None,
    ) -> None:
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.color_jitter = color_jitter
        self.blur_prob = blur_prob
        self.random_crop_scale = random_crop_scale
        self.cutout_prob = cutout_prob
        self.cutout_ratio = cutout_ratio
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.strategies = strategies or {k: True for k in DEFAULT_STRATEGIES}

    @classmethod
    def from_config(cls, config: dict[str, Any] | bool | None) -> "DetectionAugment | None":
        """从 train.augment 配置创建。config=False/None 返回 None。"""
        if config is False or config is None:
            return None
        strategies = _parse_strategies(config)
        if not any(strategies.values()):
            return None
        return cls(
            strategies=strategies,
            horizontal_flip=0.5 if strategies.get("horizontal_flip", True) else 0.0,
            vertical_flip=0.3 if strategies.get("vertical_flip", True) else 0.0,
            color_jitter=strategies.get("color_jitter", True),
            blur_prob=0.1 if strategies.get("blur", True) else 0.0,
            cutout_prob=0.3 if strategies.get("cutout", False) else 0.0,
        )

    def __call__(
        self, img: Image.Image, boxes: np.ndarray, labels: list[int] | None = None, **kwargs: Any
    ) -> tuple[Image.Image, np.ndarray, list[int] | None] | tuple[Image.Image, np.ndarray]:
        """
        img: PIL Image
        boxes: shape (N, 4)，归一化 xyxy [0,1]
        labels: 与 boxes 一一对应的类别，若提供则与 boxes 同步过滤（如 random_crop 后）。
        返回 (img, boxes) 或 (img, boxes, labels)，labels 提供时返回三元组。
        """
        if len(boxes) == 0:
            if self.strategies.get("color_jitter", True):
                img = self._apply_color_jitter(img)
            if self.strategies.get("cutout", False) and random.random() < self.cutout_prob:
                img = _cutout(img, ratio_range=self.cutout_ratio)
            return (img, boxes, labels) if labels is not None else (img, boxes)

        if self.strategies.get("random_crop", False) and random.random() < 0.5:
            img, boxes, labels = _random_crop(img, boxes, self.random_crop_scale, labels)

        if self.strategies.get("horizontal_flip", True) and random.random() < self.horizontal_flip:
            img, boxes = _hflip(img, boxes)

        if self.strategies.get("vertical_flip", True) and random.random() < self.vertical_flip:
            img, boxes = _vflip(img, boxes)

        if self.strategies.get("color_jitter", True):
            img = self._apply_color_jitter(img)

        if self.strategies.get("blur", True) and random.random() < self.blur_prob:
            radius = random.uniform(0.5, 1.5)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        if self.strategies.get("cutout", False) and random.random() < self.cutout_prob:
            img = _cutout(img, ratio_range=self.cutout_ratio)

        boxes = np.clip(boxes, 0.0, 1.0)
        return (img, boxes, labels) if labels is not None else (img, boxes)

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


def _random_crop(
    img: Image.Image,
    boxes: np.ndarray,
    scale_range: tuple[float, float] = (0.8, 1.0),
    labels: list[int] | None = None,
) -> tuple[Image.Image, np.ndarray, list[int] | None]:
    """随机裁剪中心区域并 resize 回原尺寸，bbox 同步变换。过滤退化框时同步过滤 labels。"""
    w, h = img.size
    scale = random.uniform(*scale_range)
    cw, ch = int(w * scale), int(h * scale)
    if cw <= 0 or ch <= 0:
        return img, boxes, labels
    x1 = random.randint(0, max(0, w - cw))
    y1 = random.randint(0, max(0, h - ch))
    x2, y2 = x1 + cw, y1 + ch
    img = img.crop((x1, y1, x2, y2))
    img = img.resize((w, h), Image.BILINEAR)
    boxes = boxes.copy()
    boxes[:, 0] = (boxes[:, 0] * w - x1) / cw
    boxes[:, 1] = (boxes[:, 1] * h - y1) / ch
    boxes[:, 2] = (boxes[:, 2] * w - x1) / cw
    boxes[:, 3] = (boxes[:, 3] * h - y1) / ch
    boxes = np.clip(boxes, 0.0, 1.0)
    mask = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[mask]
    if labels is not None and len(labels) == mask.shape[0]:
        labels = [labels[i] for i in range(len(labels)) if mask[i]]
    return img, boxes, labels


def _cutout(
    img: Image.Image,
    n_holes: int = 1,
    ratio_range: tuple[float, float] = (0.02, 0.15),
) -> Image.Image:
    """随机擦除矩形区域（Cutout）。"""
    w, h = img.size
    img = img.copy()
    for _ in range(n_holes):
        area = w * h * random.uniform(*ratio_range)
        side = int(area**0.5)
        if side < 2:
            continue
        x = random.randint(0, max(0, w - side))
        y = random.randint(0, max(0, h - side))
        arr = np.array(img)
        arr[y : y + side, x : x + side] = 128
        img = Image.fromarray(arr)
    return img


def _mosaic(
    img1: Image.Image,
    boxes1: np.ndarray,
    labels1: list[int],
    img2: Image.Image,
    boxes2: np.ndarray,
    labels2: list[int],
    img3: Image.Image,
    boxes3: np.ndarray,
    labels3: list[int],
    img4: Image.Image,
    boxes4: np.ndarray,
    labels4: list[int],
    target_size: tuple[int, int] = (640, 640),
) -> tuple[Image.Image, np.ndarray, list[int]]:
    """4 图拼成 2x2 Mosaic，返回 (img, boxes, labels)。boxes 归一化 [0,1]。"""
    tw, th = target_size
    hw, hh = tw // 2, th // 2
    out = Image.new("RGB", (tw, th), (114, 114, 114))
    all_boxes: list[np.ndarray] = []
    all_labels: list[int] = []

    def _paste(img: Image.Image, x0: int, y0: int, x1: int, y1: int,
              boxes: np.ndarray, labels: list[int]) -> None:
        img = img.resize((x1 - x0, y1 - y0), Image.BILINEAR)
        out.paste(img, (x0, y0))
        if boxes.shape[0] > 0:
            bx = boxes.copy()
            bx[:, 0] = (bx[:, 0] * (x1 - x0) + x0) / tw
            bx[:, 1] = (bx[:, 1] * (y1 - y0) + y0) / th
            bx[:, 2] = (bx[:, 2] * (x1 - x0) + x0) / tw
            bx[:, 3] = (bx[:, 3] * (y1 - y0) + y0) / th
            all_boxes.append(bx)
            all_labels.extend(labels)

    order = [0, 1, 2, 3]
    random.shuffle(order)
    imgs = [img1, img2, img3, img4]
    box_list = [boxes1, boxes2, boxes3, boxes4]
    lab_list = [labels1, labels2, labels3, labels4]
    positions = [(0, 0, hw, hh), (hw, 0, tw, hh), (0, hh, hw, th), (hw, hh, tw, th)]
    for i, pos_idx in enumerate(order):
        _paste(imgs[pos_idx], *positions[i], box_list[pos_idx], lab_list[pos_idx])

    if not all_boxes:
        return out, np.zeros((0, 4), dtype=np.float32), []
    boxes_out = np.clip(np.vstack(all_boxes), 0.0, 1.0)
    return out, boxes_out, all_labels


def _mixup(
    img1: Image.Image,
    boxes1: np.ndarray,
    labels1: list[int],
    img2: Image.Image,
    boxes2: np.ndarray,
    labels2: list[int],
    alpha: float = 0.2,
) -> tuple[Image.Image, np.ndarray, list[int]]:
    """两图按 alpha 混合，boxes 合并。"""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 0.5
    a1 = np.array(img1.resize(img2.size, Image.BILINEAR), dtype=np.float32)
    a2 = np.array(img2, dtype=np.float32)
    out_arr = (lam * a1 + (1 - lam) * a2).clip(0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_arr)
    boxes_out = np.vstack([boxes1, boxes2]) if boxes1.shape[0] > 0 and boxes2.shape[0] > 0 else (
        boxes1 if boxes1.shape[0] > 0 else boxes2
    )
    labels_out = labels1 + labels2
    return out_img, boxes_out.astype(np.float32), labels_out


class AugmentPipeline:
    """包装 DetectionAugment，支持需多图的 Mosaic/Mixup。"""

    def __init__(
        self,
        single_augment: DetectionAugment,
        strategies: dict[str, bool],
        image_size: tuple[int, int] = (640, 640),
        mosaic_prob: float = 0.5,
        mixup_prob: float = 0.15,
    ) -> None:
        self.single_augment = single_augment
        self.strategies = strategies
        self.image_size = image_size
        self.mosaic_prob = mosaic_prob
        self.mixup_prob = mixup_prob

    def __call__(
        self,
        img: Image.Image,
        boxes: np.ndarray,
        labels: list[int] | None = None,
        dataset: Any = None,
        index: int | None = None,
    ) -> tuple[Image.Image, np.ndarray, list[int]]:
        """返回 (img, boxes, labels)。labels 若未提供则从 boxes 长度推断为空。"""
        labels = labels or []
        if dataset is not None and index is not None and len(dataset) >= 4:
            if self.strategies.get("mosaic", False) and random.random() < self.mosaic_prob:
                others = [i for i in range(len(dataset)) if i != index]
                if len(others) >= 3:
                    idxs = [index] + random.sample(others, 3)
                    samples = [dataset._load_raw_sample(i) for i in idxs]
                    img, boxes, labels = _mosaic(
                        samples[0]["img"], samples[0]["boxes"], samples[0]["labels"],
                        samples[1]["img"], samples[1]["boxes"], samples[1]["labels"],
                        samples[2]["img"], samples[2]["boxes"], samples[2]["labels"],
                        samples[3]["img"], samples[3]["boxes"], samples[3]["labels"],
                        target_size=self.image_size,
                    )
            elif self.strategies.get("mixup", False) and random.random() < self.mixup_prob and len(dataset) >= 2:
                other = random.randint(0, len(dataset) - 1)
                if other != index:
                    s1 = dataset._load_raw_sample(index)
                    s2 = dataset._load_raw_sample(other)
                    img, boxes, labels = _mixup(
                        s1["img"], s1["boxes"], s1["labels"],
                        s2["img"], s2["boxes"], s2["labels"],
                    )

        result = self.single_augment(img, boxes, labels=labels)
        if len(result) == 3:
            img, boxes, labels = result
        else:
            img, boxes = result
        return img, boxes, labels
