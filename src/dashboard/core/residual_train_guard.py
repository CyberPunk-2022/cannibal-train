"""
启动新训练前：若存在本项目 scripts/train.py 的残留进程（无合法 running 任务认领），
则写入告警 TRN_RESIDUAL_TRAIN 并终止进程树，避免占 GPU / 卡死后续启动。
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .alert_registry import AlertCode, emit_alert, get_alert_by_id, load_alert_config
from .db import TaskStore
from .process_util import _is_pid_alive, kill_process_tree

logger = logging.getLogger("dashboard.residual_train_guard")

CODE_TRN_RESIDUAL_TRAIN = "TRN_RESIDUAL_TRAIN"


def _list_python_processes_windows() -> list[tuple[int, str]]:
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
        "| Select-Object ProcessId,CommandLine "
        "| ConvertTo-Json -Depth 2 -Compress"
    )
    kwargs: dict[str, Any] = dict(
        capture_output=True,
        text=True,
        timeout=60,
        encoding="utf-8",
        errors="replace",
    )
    if sys.platform == "win32":
        cnw = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if cnw:
            kwargs["creationflags"] = cnw
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", script], **kwargs)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("枚举 python 进程失败: %s", e)
        return []
    if r.returncode != 0 or not (r.stdout or "").strip():
        return []
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        logger.warning("解析进程列表 JSON 失败")
        return []
    if isinstance(data, dict):
        data = [data]
    out: list[tuple[int, str]] = []
    for row in data:
        pid = row.get("ProcessId")
        line = row.get("CommandLine") or ""
        if pid is None:
            continue
        try:
            out.append((int(pid), line))
        except (TypeError, ValueError):
            continue
    return out


def _list_python_processes_posix() -> list[tuple[int, str]]:
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid=", "-o", "args="],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("ps 枚举失败: %s", e)
        return []
    if r.returncode != 0:
        return []
    out: list[tuple[int, str]] = []
    for raw in r.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        out.append((pid, parts[1]))
    return out


def _list_python_processes() -> list[tuple[int, str]]:
    if sys.platform == "win32":
        return _list_python_processes_windows()
    return _list_python_processes_posix()


def _cmdline_is_project_train(cmdline: str, project_root: Path) -> bool:
    if not cmdline or "train.py" not in cmdline:
        return False
    try:
        marker = str((project_root / "scripts" / "train.py").resolve()).lower()
    except OSError:
        marker = str((project_root / "scripts" / "train.py")).lower()
    cl = cmdline.lower().replace("/", "\\")
    mk = marker.replace("/", "\\")
    return mk in cl


def _allowed_train_pids(store: TaskStore) -> set[int]:
    allowed: set[int] = set()
    for t in store.list_tasks():
        if t.get("status") != "running":
            continue
        pid = t.get("pid")
        if pid is None:
            continue
        try:
            p = int(pid)
        except (TypeError, ValueError):
            continue
        if _is_pid_alive(p):
            allowed.add(p)
    return allowed


def cleanup_residual_train_processes(
    *,
    task_id: str,
    task_name: str,
    store: TaskStore,
    project_root: str | Path,
) -> None:
    """在即将启动 task_id 前调用：清理无 running 任务认领的本项目 train.py 进程并写告警。"""
    root = Path(project_root).resolve()
    cfg = load_alert_config(store.data_dir)
    if not cfg.get("residual_train_guard_enabled", True):
        return

    allowed = _allowed_train_pids(store)
    stray: list[tuple[int, str]] = []
    for pid, cmdline in _list_python_processes():
        if not _cmdline_is_project_train(cmdline, root):
            continue
        if pid in allowed:
            continue
        if not _is_pid_alive(pid):
            continue
        stray.append((pid, cmdline))

    if not stray:
        return

    pids = [p for p, _ in stray]
    snippets = [(c[:180] + "…") if len(c) > 180 else c for _, c in stray]
    do_kill = bool(cfg.get("residual_train_guard_kill", True))
    killed: list[int] = []

    if do_kill:
        for pid, _ in stray:
            if kill_process_tree(pid, timeout_sec=15.0):
                killed.append(pid)
            else:
                logger.warning("未能终止残留训练 PID %s", pid)

    defn = get_alert_by_id(int(AlertCode.TRN_RESIDUAL_TRAIN))
    if defn is None:
        logger.error("TRN_RESIDUAL_TRAIN 未注册，无法写入告警")
        return

    alerts_path = store.data_dir / "alerts.jsonl"
    proj_id = None
    proj_name = None
    tmeta = store.get_task(task_id)
    if tmeta:
        proj_id = tmeta.get("project_id")
        if proj_id:
            pr = store.get_project(str(proj_id))
            if pr:
                proj_name = str(pr["name"])
    record = {
        "id": uuid.uuid4().hex[:16],
        "ts": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "task_name": task_name,
        "project_id": str(proj_id) if proj_id else None,
        "project_name": proj_name,
        "pid": pids[0] if len(pids) == 1 else None,
        "detail": {
            "pids": pids,
            "killed_pids": killed if do_kill else [],
            "kill_attempted": do_kill,
            "cmdlines": snippets,
            "reason": "启动新训练前发现无合法 running 任务认领的本项目 train.py 进程",
        },
    }
    emit_alert(alerts_path, record, definition=defn, cfg=cfg)
    logger.warning(
        "TRN_RESIDUAL_TRAIN 已记录，残留 PID=%s，kill=%s",
        pids,
        do_kill,
    )
