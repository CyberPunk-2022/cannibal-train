"""
全局 GPU 单槽：同一时间只允许一个占用 GPU 的后台活动（训练子进程 / 评估 / 推理）。
与 TaskManager「单 running 训练」互补：防止多个评估或评估与训练并行占 GPU。
"""
from __future__ import annotations

import threading
from typing import Literal

GpuKind = Literal["train", "eval", "inference"]

_lock = threading.Lock()
_holder: GpuKind | None = None


def try_acquire(kind: GpuKind) -> bool:
    with _lock:
        global _holder
        if _holder is not None:
            return False
        _holder = kind
        return True


def release(kind: GpuKind) -> None:
    with _lock:
        global _holder
        if _holder == kind:
            _holder = None


def current_holder() -> GpuKind | None:
    with _lock:
        return _holder


def is_busy() -> bool:
    with _lock:
        return _holder is not None
