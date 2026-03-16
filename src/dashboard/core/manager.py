"""
训练任务管理器：通过 subprocess 启动/停止训练脚本，维护进程生命周期。
同一时间只允许一个训练任务处于 running 状态（单 GPU 场景）。
支持排队：任务完成后自动启动下一个 queued 任务。
定时巡检孤儿任务（看板重启后遗留的 running 任务）。
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .db import TaskStore

logger = logging.getLogger("dashboard.manager")


class TaskManager:
    """管理训练子进程的启停与状态同步。"""

    def __init__(self, store: TaskStore, project_root: str | Path) -> None:
        self.store = store
        self.root = Path(project_root)
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._watchers: dict[str, threading.Thread] = {}
        self._on_task_started: Callable[[str, str], None] | None = None

    def on_task_started(self, cb: Callable[[str, str], None]) -> None:
        """注册回调：任务启动时调用 cb(task_id, metrics_log_path)。"""
        self._on_task_started = cb

    def start_task(self, task_id: str) -> dict[str, Any] | None:
        from .eval_lock import check_can_start_training
        try:
            check_can_start_training()
        except Exception:
            return None  # 评估进行中时无法启动，队列稍后重试

        task = self.store.get_task(task_id)
        if task is None:
            return None

        running = [t for t in self.store.list_tasks() if t["status"] == "running"]
        if running:
            return None

        out_dir = Path(task["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg = task["config"]
        cfg.setdefault("output", {})
        cfg["output"]["dir"] = str(out_dir)
        cfg["output"]["exp_name"] = "."

        train_cfg = cfg.get("train", {})
        epochs = train_cfg.get("epochs", 50)

        config_file = out_dir / "run_config.yaml"
        import yaml
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True)

        early_stop = train_cfg.get("early_stop_patience", 0)

        cmd = [
            sys.executable, str(self.root / "scripts" / "train.py"),
            "--config", str(config_file),
            "--metrics-log", task["metrics_log"],
            "--epochs", str(epochs),
            "--early-stop", str(early_stop),
        ]

        resume_from = task.get("resume_from")
        if resume_from:
            cmd.extend(["--resume", str(resume_from)])

        log_file = open(task["train_log"], "w", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        kwargs: dict[str, Any] = dict(
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.root),
            env=env,
        )
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **kwargs)
        self._procs[task_id] = proc

        self.store.update_task(
            task_id,
            status="running",
            pid=proc.pid,
            started_at=datetime.now(timezone.utc).isoformat(),
            total_epochs=epochs,
        )

        t = threading.Thread(target=self._watch_process, args=(task_id, proc, log_file), daemon=True)
        t.start()
        self._watchers[task_id] = t

        return self.store.get_task(task_id)

    def stop_task(self, task_id: str) -> dict[str, Any] | None:
        proc = self._procs.get(task_id)
        if proc is None or proc.poll() is not None:
            return self.store.update_task(task_id, status="stopped",
                                          finished_at=datetime.now(timezone.utc).isoformat())
        pid = proc.pid
        if sys.platform == "win32":
            # Windows: terminate 只杀主进程，DataLoader worker 会残留占 GPU；用 taskkill /T 杀整棵进程树
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=10,
                )
            except Exception as e:
                logger.warning("taskkill 失败，回退 terminate: %s", e)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        else:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

        return self.store.update_task(
            task_id, status="stopped",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )

    def _watch_process(self, task_id: str, proc: subprocess.Popen[str],
                       log_file: Any) -> None:
        """后台线程：等待子进程结束，更新任务状态，然后自动拉起队列中下一个任务。"""
        proc.wait()
        log_file.close()
        self._procs.pop(task_id, None)

        current = self.store.get_task(task_id)
        if current and current["status"] == "stopped":
            logger.info("任务 %s 已被手动停止，跳过状态覆盖", task_id)
            self._start_next_queued()
            return

        status = "completed" if proc.returncode == 0 else "failed"
        self.store.update_task(
            task_id, status=status,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        logger.info("任务 %s 已结束 (%s)，检查排队任务...", task_id, status)
        self._start_next_queued()

    def _start_next_queued(self) -> None:
        """从任务列表中找到最早的 queued 任务并启动。"""
        tasks = self.store.list_tasks()

        running = [t for t in tasks if t["status"] == "running"]
        if running:
            return

        queued = [t for t in tasks if t["status"] == "queued"]
        queued.sort(key=lambda t: (t.get("queue_order", 0), t.get("created_at", "")))
        if not queued:
            logger.info("队列为空，无待执行任务")
            return

        next_task = queued[0]
        logger.info("自动启动排队任务: %s (%s)", next_task["name"], next_task["id"])
        result = self.start_task(next_task["id"])
        if result and self._on_task_started:
            self._on_task_started(next_task["id"], next_task["metrics_log"])

    def sync_metrics(self, task_id: str) -> None:
        """从 metrics.jsonl 同步当前 epoch 到任务元数据。"""
        task = self.store.get_task(task_id)
        if task is None:
            return
        from src.training.metrics_logger import MetricsLogger
        ml = MetricsLogger(task["metrics_log"])
        rows = ml.read_all()
        if rows:
            last = rows[-1]
            self.store.update_task(task_id, current_epoch=last.get("epoch", 0))

    # ---- 孤儿任务巡检 ----

    def start_orphan_checker(self, interval: float = 10) -> None:
        """启动后台线程，定期检查看板重启后遗留的 running 任务。"""
        self._orphan_stop = threading.Event()
        t = threading.Thread(target=self._orphan_check_loop, args=(interval,),
                             daemon=True)
        t.start()
        self._orphan_thread = t

    def stop_orphan_checker(self) -> None:
        if hasattr(self, "_orphan_stop"):
            self._orphan_stop.set()

    def _orphan_check_loop(self, interval: float) -> None:
        while not self._orphan_stop.is_set():
            try:
                self._check_orphaned_tasks()
            except Exception:
                logger.exception("孤儿任务巡检异常")
            self._orphan_stop.wait(interval)

    def _check_orphaned_tasks(self) -> None:
        """检查状态为 running 但不在 _procs 中的任务（看板重启后遗留），
        如果其进程已退出则更新状态。"""
        for task in self.store.list_tasks():
            if task["status"] != "running":
                continue
            if task["id"] in self._procs:
                continue

            pid = task.get("pid")
            if pid and _is_pid_alive(pid):
                continue

            from src.training.metrics_logger import MetricsLogger
            ml = MetricsLogger(task["metrics_log"])
            rows = ml.read_all()

            if rows:
                last = rows[-1]
                epoch = last.get("epoch", 0)
                total = last.get("total_epochs", task.get("total_epochs", 0))
                early_stopped = last.get("early_stopped", False)
                new_status = "completed" if (epoch >= total or early_stopped) else "stopped"
            else:
                new_status = "stopped"

            self.store.update_task(
                task["id"],
                status=new_status,
                current_epoch=rows[-1].get("epoch", 0) if rows else task.get("current_epoch", 0),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            logger.info("孤儿任务 %s 状态更新为 %s", task["id"], new_status)

            if new_status in ("completed", "stopped", "failed"):
                self._start_next_queued()

    def cleanup(self) -> None:
        """看板关闭时释放引用，但不终止训练子进程，让其独立继续运行。"""
        self.stop_orphan_checker()
        self._procs.clear()
        self._watchers.clear()


def _is_pid_alive(pid: int) -> bool:
    """检查指定 PID 的进程是否仍在运行。

    注意：os.kill(pid, 0) 在 Windows 上会调用 TerminateProcess 杀掉进程，
    绝对不能用。Windows 上通过 OpenProcess + GetExitCodeProcess 判断。
    """
    if sys.platform == "win32":
        import ctypes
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
