"""
评估/推理与训练的 GPU 协调：结合全局 GPU 单槽，避免多路并行占 GPU。
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from .global_gpu_slot import is_busy


def check_can_start_eval(store: Any) -> None:
    """有训练在跑、或 GPU 槽位已被占用（评估/推理/训练）时不可再开评估/推理。"""
    running = [t for t in store.list_tasks() if t["status"] == "running"]
    if running:
        raise HTTPException(
            409,
            "当前有任务正在训练，请等待训练完成后再进行评估或推理，否则 GPU 可能过载",
        )
    if is_busy():
        raise HTTPException(
            409,
            "GPU 正被其他评估、推理或训练占用，请稍后再试",
        )
