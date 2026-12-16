"""
评估可视化：在图像上绘制预测框与 GT 框并保存；多模型对比表格。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw


# 默认 BGR 颜色：绿=GT，红=预测
COLOR_GT = (0, 255, 0)
COLOR_PRED = (0, 0, 255)


def _label_to_display(
    labels: list[str] | list[int] | None,
    index: int,
    class_names: list[str] | None,
) -> str:
    """根据 labels[index]（类别下标或名称）与 class_names 得到显示用字符串。"""
    if not labels or index >= len(labels):
        return ""
    if class_names is None:
        return str(labels[index])
    idx = labels[index]
    if isinstance(idx, str):
        return idx
    return class_names[idx] if 0 <= idx < len(class_names) else str(idx)


@lru_cache(maxsize=16)
def _get_label_font(size: int):
    """Find a CJK font, with a portable label fallback for headless machines."""
    import os
    import shutil
    import subprocess
    from PIL import ImageFont

    candidates = [
        os.environ.get("VIZ_FONT_PATH", "") or os.environ.get("VIS_FONT_PATH", ""),
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    if shutil.which("fc-list"):
        try:
            result = subprocess.run(
                ["fc-list", ":lang=zh", "--format=%{file}\\n"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            candidates.extend(result.stdout.splitlines())
        except (OSError, subprocess.SubprocessError):
            pass
    for path in candidates:
        if path and Path(path).is_file():
            try:
                font = ImageFont.truetype(path, size=size)
                # Reject a font whose Chinese glyphs are missing.
                glyphs = [bytes(font.getmask(c)) for c in "图像标注"]
                if len(set(glyphs)) >= 3:
                    return font
            except (OSError, ValueError):
                continue
    return None


def _draw_label(image, draw, font, text, box, color, is_gt, occupied):
    """Place a readable label inside the image, preferring opposite sides."""
    w, h = image.size
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tw, th = right - left, bottom - top
    bw, bh = tw + 4, th + 4
    x1, y1, x2, y2 = box
    above, below = y1 - bh - 2, y2 + 2
    ys = [above, below] if is_gt else [below, above]
    candidates = [(x, y) for y in ys for x in (x1, x2 - bw, x2 + 2, x1 - bw)]

    def clamp(x, y):
        x = max(0, min(x, w - bw))
        y = max(0, min(y, h - bh))
        return (x, y, min(w, x + bw), min(h, y + bh))

    def overlap(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    rects = [clamp(x, y) for x, y in candidates]
    rect = min(rects, key=lambda r: sum(overlap(r, o) for o in occupied) + overlap(r, box))
    x, y = rect[:2]
    # Use a solid background to keep labels readable on light images.
    bg = (0, 105, 35) if is_gt else (170, 25, 25)
    draw.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1), fill=bg)
    draw.text((x + 2 - left, y + 2 - top), text, font=font, fill=(255, 255, 255))
    occupied.append(rect)


def draw_boxes_on_image(
    image: np.ndarray,
    pred_boxes: torch.Tensor,
    pred_labels: list[str] | list[int],
    pred_scores: torch.Tensor | None = None,
    gt_boxes: torch.Tensor | None = None,
    gt_labels: list[str] | list[int] | None = None,
    class_names: list[str] | None = None,
    *,
    in_normalized: bool = True,
    thickness: int = 2,
    max_labels: int | None = None,
) -> np.ndarray:
    """
    image: BGR, (H, W, 3)；boxes 为 xyxy，若 in_normalized 则 [0,1] 会乘 H,W 转为像素。
    """
    h, w = image.shape[:2]
    out = image.copy()
    label_items = []
    font = _get_label_font(max(11, min(18, round(h * 0.13))))
    if font is None and class_names:
        class_names = [name if name.isascii() else str(i) for i, name in enumerate(class_names)]

    if in_normalized:

        def to_px(box: torch.Tensor) -> tuple[int, int, int, int]:
            x1, y1, x2, y2 = box.tolist()
            return int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
    else:

        def to_px(box: torch.Tensor) -> tuple[int, int, int, int]:
            x1, y1, x2, y2 = box.tolist()
            return int(x1), int(y1), int(x2), int(y2)

    if gt_boxes is not None and gt_boxes.numel() > 0:
        for j in range(gt_boxes.size(0)):
            x1, y1, x2, y2 = to_px(gt_boxes[j])
            label = _label_to_display(gt_labels, j, class_names)
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_GT, thickness)
            if label:
                label_items.append((f"GT:{label}", (x1, y1, x2, y2), COLOR_GT, True))

    if pred_boxes.numel() > 0:
        for j in range(pred_boxes.size(0)):
            x1, y1, x2, y2 = to_px(pred_boxes[j])
            sc = pred_scores[j].item() if pred_scores is not None and j < pred_scores.size(0) else 0.0
            lbl = _label_to_display(pred_labels, j, class_names)
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_PRED, thickness)
            txt = f"{lbl}:{sc:.2f}" if pred_scores is not None else lbl
            if txt:
                label_items.append((txt, (x1, y1, x2, y2), COLOR_PRED, False))

    if label_items:
        rgb = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(rgb)

        occupied = []
        for text, box, color, is_gt in label_items[:max_labels]:
            _draw_label(rgb, draw, font, text, box, color, is_gt, occupied)
        out = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return out


def read_image_for_visualization(image_path: str | Path) -> np.ndarray:
    """Read ordinary image or a LabelMe JSON with imageData/imagePath as BGR."""
    import base64
    import io
    import json
    from PIL import Image

    path = Path(image_path)
    if not str(image_path).strip():
        raise ValueError("Empty image path: provide the LabelMe JSON path")
    if not path.is_file():
        raise FileNotFoundError(f"Visualization source does not exist: {path}")

    if path.suffix.lower() == ".json":
        annotation = json.loads(path.read_text(encoding="utf-8"))
        payload = annotation.get("imageData")
        if payload:
            data = base64.b64decode(payload)
            with Image.open(io.BytesIO(data)) as img:
                rgb = np.asarray(img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        image_name = annotation.get("imagePath")
        if not image_name:
            raise FileNotFoundError(f"LabelMe JSON has no imageData or imagePath: {path}")
        candidates = [
            path.parent / image_name,
            path.parent / Path(image_name).name,
        ]
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() != ".json":
                return read_image_for_visualization(candidate)
        raise FileNotFoundError(f"Image not found for LabelMe JSON {path}; imagePath={image_name!r}")

    # imdecode works with non-ASCII paths in cases where cv2.imread struggles.
    encoded = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"OpenCV cannot decode visualization image: {path}")
    return img


def save_visualization(
    image_path: str | Path,
    pred: dict[str, Any],
    gt: dict[str, Any],
    out_path: str | Path,
    class_names: list[str],
    *,
    in_normalized: bool = True,
) -> None:
    """Draw pred and GT, then save as a real image file; fail loudly on errors."""
    img = read_image_for_visualization(image_path)

    pred_boxes = torch.as_tensor(pred["boxes"], dtype=torch.float32).reshape(-1, 4)
    pred_labels = torch.as_tensor(pred["labels"], dtype=torch.int64).tolist()
    pred_scores = torch.as_tensor(pred.get("scores", []), dtype=torch.float32)
    gt_boxes = torch.as_tensor(gt["boxes"], dtype=torch.float32).reshape(-1, 4)
    gt_labels = torch.as_tensor(gt["labels"], dtype=torch.int64).tolist()

    out = draw_boxes_on_image(
        img,
        pred_boxes,
        pred_labels,
        pred_scores,
        gt_boxes,
        gt_labels,
        class_names=class_names,
        in_normalized=in_normalized,
    )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
        raise ValueError(f"Visualization output requires image extension, got {dest}")
    success, encoded = cv2.imencode(dest.suffix.lower(), out)
    if not success:
        raise RuntimeError(f"OpenCV cannot encode visualization image: {dest}")
    encoded.tofile(str(dest))
    if not dest.is_file() or dest.stat().st_size == 0:
        raise IOError(f"Visualization image was not written: {dest}")


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """Readable detection metrics, with separate AP and operating-point conventions."""
    ious = metrics.get("iou_thresholds", [0.5, 0.75])
    iou_text = ", ".join(f"{float(x):.2f}" for x in ious)
    ap_floor = float(metrics.get("ap_score_threshold", 0.001))
    op_conf = float(metrics.get("operating_score_threshold", 0.25))
    op_iou = float(metrics.get("operating_iou_threshold", 0.50))

    lines = [
        "## 检测指标",
        "",
        f"- **mAP** (IoU: {iou_text}): {metrics.get('mAP', 0):.4f}",
        f"- **AP50**: {metrics.get('AP50', 0):.4f}",
        f"- **AP75**: {metrics.get('AP75', 0):.4f}",
        f"- **AP 候选框置信度下限**: {ap_floor:.4f}",
        f"- **Precision** (conf≥{op_conf:.3f}, IoU≥{op_iou:.2f}): {metrics.get('precision', 0):.4f}",
        f"- **Recall** (conf≥{op_conf:.3f}, IoU≥{op_iou:.2f}): {metrics.get('recall', 0):.4f}",
        f"- **TP / FP / FN**: {metrics.get('tp', 0)} / {metrics.get('fp', 0)} / {metrics.get('fn', 0)}",
        "",
        "### 各类别 AP",
        "",
    ]
    for row in metrics.get("per_class", []):
        name = row.get("class", "")
        ap50 = row.get("AP0.5")
        ap75 = row.get("AP0.75")
        f50 = "N/A" if ap50 is None else f"{ap50:.4f}"
        f75 = "N/A" if ap75 is None else f"{ap75:.4f}"
        lines.append(f"- {name}: AP50={f50}, AP75={f75}, num_gt={row.get('num_gt', 0)}")
    return "\n".join(lines)


def format_compare_table(rows: list[dict[str, Any]], model_key: str = "model") -> str:
    """多模型对比：rows 为每模型的指标字典，需含 model_key 与 mAP/AP50 等。"""
    if not rows:
        return ""
    lines = ["## 多模型对比", ""]
    headers = [model_key, "mAP", "AP50", "AP75", "Precision", "Recall"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        name = r.get(model_key, "")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(name),
                    f"{r.get('mAP', 0):.4f}",
                    f"{r.get('AP50', 0):.4f}",
                    f"{r.get('AP75', 0):.4f}",
                    f"{r.get('precision', 0):.4f}",
                    f"{r.get('recall', 0):.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)
