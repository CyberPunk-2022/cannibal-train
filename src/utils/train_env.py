"""
训练子进程环境变量：看板与 scripts/train.py 写入，trainer / dataset 读取。

前缀 ``CVTRAIN_``（computer vision training）；仍识别已弃用的 ``COTTON_*`` 以便旧脚本与 shell 配置兼容。
"""
from __future__ import annotations

import os

ENV_CUDA_LAUNCH_BLOCKING = "CVTRAIN_CUDA_LAUNCH_BLOCKING"
LEGACY_CUDA_LAUNCH_BLOCKING = "COTTON_CUDA_LAUNCH_BLOCKING"
ENV_DEBUG_TRAIN = "CVTRAIN_DEBUG"
LEGACY_DEBUG_TRAIN = "COTTON_DEBUG_TRAIN"


def read_cuda_launch_blocking_str(*, default: str = "1") -> str:
    """返回是否启用同步 CUDA 的语义字符串（新变量优先）。"""
    for key in (ENV_CUDA_LAUNCH_BLOCKING, LEGACY_CUDA_LAUNCH_BLOCKING):
        raw = os.environ.get(key)
        if raw is not None:
            return raw.strip().lower()
    return default.strip().lower()


def is_debug_train_env() -> bool:
    """诊断模式：在训练关键路径打 ``[TRACE]``。"""
    for key in (ENV_DEBUG_TRAIN, LEGACY_DEBUG_TRAIN):
        raw = os.environ.get(key)
        if raw is None:
            continue
        if raw.strip().lower() in ("1", "true", "yes"):
            return True
    return False
