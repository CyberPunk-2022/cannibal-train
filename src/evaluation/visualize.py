"""
评估可视化：在图像上绘制预测框与 GT 框并保存；多模型对比表格。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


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
    idx = labels[index] if isinstance(labels[index], int) else labels[index]
    return class_names[idx] if 0 <= idx < len(class_names) else str(idx)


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
) -> np.ndarray:
    """
    image: BGR, (H, W, 3)；boxes 为 xyxy，若 in_normalized 则 [0,1] 会乘 H,W 转为像素。
    """
    h, w = image.shape[:2]
    out = image.copy()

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
                cv2.putText(out, f"GT:{label}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GT, 1)

    if pred_boxes.numel() > 0:
        for j in range(pred_boxes.size(0)):
            x1, y1, x2, y2 = to_px(pred_boxes[j])
            sc = pred_scores[j].item() if pred_scores is not None and j < pred_scores.size(0) else 0.0
            lbl = _label_to_display(pred_labels, j, class_names)
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_PRED, thickness)
            txt = f"{lbl}:{sc:.2f}" if pred_scores is not None else lbl
            if txt:
                cv2.putText(out, txt, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PRED, 1)

    return out


def save_visualization(
    image_path: str | Path,
    pred: dict[str, Any],
    gt: dict[str, Any],
    out_path: str | Path,
    class_names: list[str],
    *,
    in_normalized: bool = True,
) -> None:
    """读取图像，画 pred 与 gt 框，保存到 out_path。"""
    img = cv2.imread(str(image_path))
    if img is None:
        return
    pred_boxes = pred["boxes"] if isinstance(pred["boxes"], torch.Tensor) else torch.tensor(pred["boxes"])
    pred_labels = pred["labels"]
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.tolist()
    pred_scores = pred.get("scores")
    if pred_scores is not None and not isinstance(pred_scores, torch.Tensor):
        pred_scores = torch.tensor(pred_scores)
    gt_boxes = gt["boxes"] if isinstance(gt["boxes"], torch.Tensor) else torch.tensor(gt["boxes"])
    gt_labels = gt["labels"]
    if isinstance(gt_labels, torch.Tensor):
        gt_labels = gt_labels.tolist()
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """将指标字典格式化为可读表格（Markdown 或纯文本）。"""
    lines = [
        "## 检测指标",
        "",
        f"- **mAP** (IoU 0.5:0.75 平均): {metrics.get('mAP', 0):.4f}",
        f"- **AP50**: {metrics.get('AP50', 0):.4f}",
        f"- **AP75**: {metrics.get('AP75', 0):.4f}",
        f"- **Precision**: {metrics.get('precision', 0):.4f}",
        f"- **Recall**: {metrics.get('recall', 0):.4f}",
        "",
        "### 各类别 AP",
        "",
    ]
    for row in metrics.get("per_class", []):
        name = row.get("class", "")
        ap50 = row.get("AP0.5", row.get("AP50", 0))
        ap75 = row.get("AP0.75", row.get("AP75", 0))
        lines.append(f"- {name}: AP50={ap50:.4f}, AP75={ap75:.4f}")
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
            "| " + " | ".join([
                str(name),
                f"{r.get('mAP', 0):.4f}",
                f"{r.get('AP50', 0):.4f}",
                f"{r.get('AP75', 0):.4f}",
                f"{r.get('precision', 0):.4f}",
                f"{r.get('recall', 0):.4f}",
            ]) + " |"
        )
    return "\n".join(lines)
