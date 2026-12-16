"""
进程工具：PID 存活检测、整棵进程树终止（训练子进程 / 残留清理共用）。
"""
from __future__ import annotations

import ctypes
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

logger = logging.getLogger("dashboard.process_util")


def _is_pid_alive(pid: int) -> bool:
    """检查指定 PID 的进程是否仍在运行。

    注意：os.kill(pid, 0) 在 Windows 上会调用 TerminateProcess 杀掉进程，
    绝对不能用。Windows 上通过 OpenProcess + GetExitCodeProcess 判断。
    """
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if handle == 0:
            return False
        exit_code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return exit_code.value == STILL_ACTIVE
    else:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False


def kill_process_tree(pid: int, *, timeout_sec: float = 10.0) -> bool:
    """终止进程及其子进程（Windows: taskkill /T；Unix: SIGTERM 进程组）。"""
    if pid <= 0:
        return False
    if not _is_pid_alive(pid):
        return True
    try:
        if sys.platform == "win32":
            kwargs: dict[str, Any] = dict(
                capture_output=True,
                timeout=timeout_sec,
            )
            cnw = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if cnw:
                kwargs["creationflags"] = cnw
            r = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                **kwargs,
            )
            return r.returncode == 0
        else:
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return True
    except Exception as e:
        logger.warning("kill_process_tree(%s) 失败: %s", pid, e)
        return False


def stop_training_process(task: dict[str, Any], root: Path, proc: subprocess.Popen | None) -> bool:
    """Stop only this run's worker and wait for its exit before releasing the slot."""
    pid = proc.pid if proc is not None else task.get("pid")
    if not pid or pid <= 0:
        return False
    if proc is not None and proc.poll() is not None:
        return True
    try:
        worker = psutil.Process(pid)
        if proc is None:
            # A PID from SQLite may already belong to a different process.
            args = worker.cmdline()
            expected = [
                str(root / "scripts" / "train.py"), "--config",
                str(Path(task["output_dir"]) / "run_config.yaml"),
                "--metrics-log", task["metrics_log"],
            ]
            if args[1:6] != expected:
                return False
        children = worker.children(recursive=True)
        worker.terminate()
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        else:
            try:
                worker.wait(timeout=10)
            except psutil.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)
        _, alive = psutil.wait_procs(children, timeout=2)
        for child in alive:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        return True
    except psutil.NoSuchProcess:
        return True
    except (psutil.Error, OSError, subprocess.TimeoutExpired):
        logger.exception("无法确认训练进程 %s 已退出", pid)
        return False
