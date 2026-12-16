"""
LabelMe JSON 解析：读取 JSON，解析 shapes（rectangle），转换为统一 bbox + label_id。
优先从 imageData 反序列化图片，无此字段或反序列化失败时再按 imagePath 读取文件。
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image


def parse_shape_to_bbox(
        shape: dict[str, Any],
        class_names: list[str],
) -> tuple[list[float], int] | None:
    """
    将单个 shape 转为 xyxy bbox 与 class_id。
    仅支持 shape_type == "rectangle"。
    """
    if shape.get("shape_type") != "rectangle":
        return None
    points = shape.get("points")
    if not points or len(points) != 2:
        return None
    label = shape.get("label")
    if label not in class_names:
        return None
    # points: [[x1,y1], [x2,y2]] -> x_min, y_min, x_max, y_max
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    # 避免退化成线/点
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    bbox = [float(x_min), float(y_min), float(x_max), float(y_max)]
    class_id = class_names.index(label)
    return (bbox, class_id)


def load_labelme(
        json_path: str | Path,
        data_root: str | Path,
        class_names: list[str],
        *,
        normalize_bbox: bool = True,
) -> dict[str, Any]:
    """
    加载单张 LabelMe JSON，返回统一格式。
    """
    json_path = Path(json_path)
    data_root = Path(data_root)
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    height = int(raw.get("imageHeight", 0))
    width = int(raw.get("imageWidth", 0))
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid imageHeight/imageWidth in {json_path}")

    # 优先从 imageData 反序列化；无此字段或失败则用 imagePath 读文件
    image_from_data: Image.Image | None = None
    image_data_raw = raw.get("imageData")
    if image_data_raw:
        try:
            data = base64.b64decode(image_data_raw)
            image_from_data = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            image_from_data = None

    if image_from_data is None:
        # 回退：按 imagePath 解析并校验文件存在
        image_path_raw = raw.get("imagePath", "")
        if not image_path_raw:
            stem = json_path.stem
            for ext in (".bmp", ".jpg", ".jpeg", ".png"):
                candidate = json_path.parent / f"{stem}{ext}"
                if candidate.exists():
                    image_path = candidate
                    break
            else:
                raise FileNotFoundError(f"No image found for {json_path}")
        else:
            image_path = (json_path.parent / image_path_raw).resolve()
            if not image_path.exists():
                image_path = (data_root / image_path_raw).resolve()
            if not image_path.exists():
                fallback = json_path.parent / Path(image_path_raw).name
                if fallback.exists():
                    image_path = fallback
                else:
                    fallback = data_root / Path(image_path_raw).name
                    if fallback.exists():
                        image_path = fallback
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path_raw} -> {image_path}")
        image_path_str = str(image_path)
    else:
        # Embedded imageData still has an actual source JSON path.
        # Return it so visualization can reopen the embedded image.
        image_path_str = str(json_path.resolve())

    boxes: list[list[float]] = []
    labels: list[int] = []
    for s in raw.get("shapes", []):
        out = parse_shape_to_bbox(s, class_names)
        if out is None:
            continue
        bbox, cls_id = out
        if normalize_bbox:
            bbox = [
                bbox[0] / width,
                bbox[1] / height,
                bbox[2] / width,
                bbox[3] / height,
            ]
        boxes.append(bbox)
        labels.append(cls_id)

    out: dict[str, Any] = {
        "image_path": image_path_str,
        "height": height,
        "width": width,
        "boxes": boxes,
        "labels": labels,
        "num_boxes": len(boxes),
    }
    if image_from_data is not None:
        out["image"] = image_from_data
    return out
