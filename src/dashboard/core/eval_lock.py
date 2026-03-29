"""
评估/推理与训练的 GPU 协调：结合全局 GPU 单槽，避免多路并行占 GPU。
"""
from __future__ import annotations

import threading
from typing import Any

from fastapi import HTTPException

from .global_gpu_slot import current_holder, is_busy

_lock = threading.Lock()
_eval_in_progress = False


def set_eval_in_progress(flag: bool) -> None:
    with _lock:
        global _eval_in_progress
        _eval_in_progress = flag


def is_eval_in_progress() -> bool:
    with _lock:
        return _eval_in_progress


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


def check_can_start_training() -> None:
    """GPU 槽位非空或旧式「评估进行中」标记为真时不可启动训练。"""
    if is_eval_in_progress():
        raise HTTPException(
            409,
            "当前有评估或推理正在进行，请等待完成后再启动训练，否则 GPU 可能过载",
        )
    if is_busy():
        raise HTTPException(
            409,
            "GPU 正被占用，请等待当前训练/评估/推理结束后再启动训练",
        )


