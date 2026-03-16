"""
评估/推理与训练的 GPU 互斥锁。
有任务训练时不可进行评估，评估进行时不可启动训练，避免 GPU 过载。
"""
from __future__ import annotations

import threading
from typing import Any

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
    """若当前有训练任务在跑则抛出，供 eval/inference 调用。"""
    running = [t for t in store.list_tasks() if t["status"] == "running"]
    if running:
        from fastapi import HTTPException
        raise HTTPException(
            409,
            "当前有任务正在训练，请等待训练完成后再进行评估，否则 GPU 可能过载",
        )


def check_can_start_training() -> None:
    """若当前有评估/推理在进行则抛出，供 start_task 调用。"""
    if is_eval_in_progress():
        from fastapi import HTTPException
        raise HTTPException(
            409,
            "当前有评估或推理正在进行，请等待完成后再启动训练，否则 GPU 可能过载",
        )
