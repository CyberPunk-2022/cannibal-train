"""
内置告警注册：在 create_app 等入口处调用 register_builtin_alerts() 一次（幂等）。

内置告警的「大表」集中在 _builtin_alert_definitions() 返回的 list 中；
新增告警时只在该列表中追加一行 AlertDefinition，无需重复写 register_alert。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .alert_registry import AlertDefinition

logger = logging.getLogger("dashboard.alert_definitions")

_registered = False


def _builtin_alert_definitions() -> list[AlertDefinition]:
    """内置告警表：在此列表中追加新告警即可（避免 N 个告警写 N 次 register_alert）。

    放在函数内延迟 import，避免与 alert_monitor / residual_train_guard 的循环依赖。
    """
    from .alert_monitor import poll_trn_gpu_idle_alerts, post_fire_trn_gpu_idle
    from .alert_registry import AlertCode, AlertDefinition
    from .residual_train_guard import cleanup_residual_train_processes

    return [
        AlertDefinition(
            id=int(AlertCode.TRN_GPU_IDLE),
            slug="TRN_GPU_IDLE",
            display_name="训练中整卡 GPU 利用率持续过低",
            poll_tick=poll_trn_gpu_idle_alerts,
            post_fire=post_fire_trn_gpu_idle,
        ),
        AlertDefinition(
            id=int(AlertCode.TRN_RESIDUAL_TRAIN),
            slug="TRN_RESIDUAL_TRAIN",
            display_name="启动训练前残留本项目的 train.py 进程",
            before_train_start=cleanup_residual_train_processes,
            post_fire=None,
        ),
    ]


def register_builtin_alerts() -> None:
    """将内置表中的每条定义注册进全局注册表。"""
    global _registered
    if _registered:
        return

    from .alert_registry import register_alert

    definitions = _builtin_alert_definitions()
    for defn in definitions:
        register_alert(defn)
    _registered = True
    logger.debug("内置告警定义已注册: %s 条", len(definitions))
