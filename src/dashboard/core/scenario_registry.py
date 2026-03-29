"""
训练场景扩展点：当前仅 ``detection``；后续可在此注册 segmentation / classification 等启动逻辑。

看板创建任务时校验 ``projects.task_type``；实际子进程命令行由 ``TaskManager`` 按类型分支（现仅走 detection）。
"""
from __future__ import annotations

SUPPORTED_TASK_TYPES: frozenset[str] = frozenset({"detection"})


def assert_detection(task_type: str) -> None:
    from fastapi import HTTPException

    if task_type not in SUPPORTED_TASK_TYPES:
        raise HTTPException(
            400,
            f"不支持的 task_type={task_type!r}，当前仅 {', '.join(sorted(SUPPORTED_TASK_TYPES))}",
        )
