"""
评估模块：指标（mAP/AP50/AP75、P/R）、评估流程、可视化与多模型对比。
"""
from .metrics import compute_detection_metrics
from .evaluator import run_evaluation, evaluate_checkpoint
from .visualize import (
    draw_boxes_on_image,
    save_visualization,
    format_metrics_table,
    format_compare_table,
)

__all__ = [
    "compute_detection_metrics",
    "run_evaluation",
    "evaluate_checkpoint",
    "draw_boxes_on_image",
    "save_visualization",
    "format_metrics_table",
    "format_compare_table",
]
