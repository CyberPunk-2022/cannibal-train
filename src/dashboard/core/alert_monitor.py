"""
训练中 GPU 利用率过低告警：异步轮询 nvidia-smi，经注册表写入 SQLite alerts 表并执行后处理。
与 MetricsMonitor 并列，由 app lifespan 启停。
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import time
from typing import Any

from .alert_registry import (
    AlertCode,
    emit_alert,
    get_alert_by_id,
    iter_poll_alerts,
    load_alert_config,
)
from .db import TaskStore
from .process_util import _is_pid_alive

logger = logging.getLogger("dashboard.alert_monitor")

# 兼容旧代码引用字符串码
CODE_TRN_GPU_IDLE = "TRN_GPU_IDLE"


@dataclass
class AlertMonitor:
    """对 running 训练任务轮询 GPU；连续低于阈值达到时长则写入告警表。"""

    data_dir: Path
    store: TaskStore
    config: dict[str, Any] = field(default_factory=dict)

    _running: bool = False
    _task: asyncio.Task[None] | None = None
    _consecutive_low: int = 0
    _last_fired: dict[tuple[str, int], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config:
            self.config = load_alert_config(self.data_dir)
        # 历史兼容：emit_alert 仍接受 data_dir / "alerts.jsonl" 以解析 data_dir
        self.alerts_path = self.data_dir / "alerts.jsonl"

    def reload_config(self) -> None:
        self.config = load_alert_config(self.data_dir)

    async def start(self) -> None:
        self.reload_config()
        if not self.config.get("enabled", True):
            logger.info("告警监控已禁用 (alert_config enabled=false)")
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("告警监控已启动 interval=%ss", self.config.get("poll_interval_sec"))

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        interval = float(self.config.get("poll_interval_sec", 30))
        while self._running:
            try:
                await asyncio.to_thread(self._tick)
            except Exception:
                logger.exception("告警 tick 异常")
            await asyncio.sleep(interval)

    def _tick(self) -> None:
        for defn in iter_poll_alerts():
            if defn.poll_tick is not None:
                try:
                    defn.poll_tick(self)
                except Exception:
                    logger.exception("告警 poll_tick 异常 slug=%s", defn.slug)


def _query_gpu_utilization_pct() -> int | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 15,
    }
    if sys.platform == "win32":
        cnw = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if cnw:
            kwargs["creationflags"] = cnw
    try:
        out = subprocess.run(cmd, **kwargs)
        if out.returncode != 0 or not (out.stdout or "").strip():
            logger.debug(
                "nvidia-smi 非零退出或空输出: %s",
                (out.stderr or "")[:200] if out.stderr else "",
            )
            return None
        line = out.stdout.strip().splitlines()[0].strip()
        return int(line)
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired, OSError) as e:
        logger.debug("查询 GPU 利用率失败: %s", e)
        return None


def _subprocess_kwargs_base() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"capture_output": True, "text": True}
    if sys.platform == "win32":
        cnw = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if cnw:
            kwargs["creationflags"] = cnw
    return kwargs


def _trn_gpu_idle_pyspy_dump_to_log(
    data_dir: Path,
    *,
    pid: int,
    task_id: str,
    alert_record_id: str,
    timeout_sec: float,
    max_log_bytes: int,
) -> None:
    exe = shutil.which("py-spy")
    if not exe:
        logger.warning(
            "TRN_GPU_IDLE 后处理：未找到 py-spy（PATH），跳过线程 dump；安装: pip install py-spy",
        )
        return
    cmd = [exe, "dump", "-p", str(pid)]
    kwargs = _subprocess_kwargs_base()
    kwargs["timeout"] = timeout_sec
    try:
        proc = subprocess.run(cmd, **kwargs)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        logger.warning("TRN_GPU_IDLE py-spy dump 执行失败 pid=%s: %s", pid, e)
        return

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        logger.warning(
            "TRN_GPU_IDLE py-spy dump 非零退出 code=%s pid=%s stderr=%s",
            proc.returncode,
            pid,
            (err or out)[:2000],
        )
        return

    body = out if out else "(py-spy 无 stdout 输出)"
    dump_dir = data_dir / "pyspy_dumps"
    dump_path = dump_dir / f"TRN_GPU_IDLE_{task_id}_{alert_record_id}.txt"

    if len(body.encode("utf-8", errors="replace")) > max_log_bytes:
        dump_dir.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(body, encoding="utf-8", errors="replace")
        preview = body[: max_log_bytes // 2] + "\n... [truncated for log; full dump in file]\n"
        logger.info(
            "TRN_GPU_IDLE py-spy dump pid=%s task_id=%s 完整输出已写入 %s (%d 字节)，以下为日志预览:\n%s",
            pid,
            task_id,
            dump_path,
            len(body.encode("utf-8", errors="replace")),
            preview,
        )
    else:
        logger.info(
            "TRN_GPU_IDLE py-spy dump pid=%s task_id=%s:\n%s",
            pid,
            task_id,
            body,
        )


def post_fire_trn_gpu_idle(record: dict[str, Any], ctx: dict[str, Any]) -> None:
    """注册表挂载：TRN_GPU_IDLE 的 py-spy 后处理。"""
    cfg = ctx.get("config") or {}
    if not cfg.get("trn_gpu_idle_pyspy_dump", True):
        return
    data_dir = ctx.get("data_dir")
    if not isinstance(data_dir, Path):
        return
    pid = record.get("pid")
    task_id = str(record.get("task_id", ""))
    rid = str(record.get("id", ""))
    if pid is None:
        return
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return
    _trn_gpu_idle_pyspy_dump_to_log(
        data_dir,
        pid=pid_i,
        task_id=task_id,
        alert_record_id=rid,
        timeout_sec=float(cfg.get("pyspy_timeout_sec", 30)),
        max_log_bytes=int(cfg.get("pyspy_log_max_bytes", 100_000)),
    )


def poll_trn_gpu_idle_alerts(monitor: AlertMonitor) -> None:
    """注册表挂载：轮询检测 TRN_GPU_IDLE。"""
    monitor.reload_config()
    cfg = monitor.config
    if not cfg.get("enabled", True):
        monitor._consecutive_low = 0
        return

    defn = get_alert_by_id(int(AlertCode.TRN_GPU_IDLE))
    if defn is None:
        logger.warning("TRN_GPU_IDLE 未注册，跳过 poll")
        return

    running = [
        t
        for t in monitor.store.list_tasks()
        if t.get("status") == "running" and t.get("pid") is not None
    ]
    if not running:
        monitor._consecutive_low = 0
        return

    alive = []
    for t in running:
        try:
            pid = int(t["pid"])
        except (TypeError, ValueError):
            continue
        if _is_pid_alive(pid):
            alive.append(t)
    if not alive:
        monitor._consecutive_low = 0
        return

    util = _query_gpu_utilization_pct()
    if util is None:
        return

    threshold = int(cfg.get("gpu_util_threshold_pct", 8))
    duration_sec = int(cfg.get("gpu_low_duration_sec", 180))
    poll = float(cfg.get("poll_interval_sec", 30))

    if util <= threshold:
        monitor._consecutive_low += 1
    else:
        monitor._consecutive_low = 0
        return

    elapsed = monitor._consecutive_low * poll
    if elapsed < duration_sec:
        return

    cooldown = float(cfg.get("cooldown_sec", 3600))
    now = time()
    aid = defn.id
    fired_any = False

    for task in alive:
        tid = str(task["id"])
        key = (tid, aid)
        if key in monitor._last_fired and (now - monitor._last_fired[key]) < cooldown:
            continue
        proj_id = task.get("project_id")
        proj_name = ""
        if proj_id:
            pr = monitor.store.get_project(str(proj_id))
            if pr:
                proj_name = str(pr["name"])
        record = {
            "id": uuid.uuid4().hex[:16],
            "ts": datetime.now(timezone.utc).isoformat(),
            "task_id": tid,
            "task_name": task.get("name", ""),
            "project_id": str(proj_id) if proj_id else None,
            "project_name": proj_name or None,
            "pid": int(task["pid"]),
            "detail": {
                "gpu_util": util,
                "threshold_pct": threshold,
                "duration_sec": int(elapsed),
                "poll_interval_sec": poll,
            },
        }
        emit_alert(
            monitor.alerts_path,
            record,
            definition=defn,
            cfg=cfg,
            extra_post_ctx={"data_dir": monitor.data_dir},
        )
        monitor._last_fired[key] = now
        fired_any = True
        logger.warning(
            "告警 %s 任务=%s (%s) GPU=%s%%<=%s%% 持续约%ss",
            defn.slug,
            tid,
            task.get("name"),
            util,
            threshold,
            int(elapsed),
        )

    if fired_any:
        monitor._consecutive_low = 0
