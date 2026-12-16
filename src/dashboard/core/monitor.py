"""
指标文件监听器：定期轮询 JSONL 文件变化，将新行通过回调推送。
不依赖 watchfiles，纯轮询实现，更轻量。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

from .db import TaskStore


class MetricsMonitor:
    """异步轮询 JSONL 文件，发现新行时调用回调。"""

    def __init__(self, poll_interval: float = 1.0) -> None:
        self.poll_interval = poll_interval
        self._watches: dict[str, int] = {}
        self._callbacks: list[Callable[[str, dict[str, Any]], Awaitable[None]]] = []
        self._running = False
        self._task: asyncio.Task[None] | None = None

    def on_new_metrics(self, cb: Callable[[str, dict[str, Any]], Awaitable[None]]) -> None:
        self._callbacks.append(cb)

    def watch(self, task_id: str, metrics_path: str) -> None:
        p = Path(metrics_path)
        lines = _count_lines(p) if p.exists() else 0
        self._watches[task_id] = lines

    def unwatch(self, task_id: str) -> None:
        self._watches.pop(task_id, None)

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _poll_loop(self) -> None:
        while self._running:
            for task_id in list(self._watches.keys()):
                old_count = self._watches[task_id]
                task_store: TaskStore | None = getattr(self, "_store", None)
                if task_store:
                    task = task_store.get_task(task_id)
                    if task is None:
                        self.unwatch(task_id)
                        continue
                    if task["status"] != "running":
                        # Consume the final lines once, then stop polling this file.
                        self.unwatch(task_id)
                    path = Path(task["metrics_log"])
                else:
                    continue

                if not path.exists():
                    continue

                lines = _read_lines(path)
                new_lines = lines[old_count:]
                if new_lines:
                    if task_id in self._watches:
                        self._watches[task_id] = len(lines)
                    for line in new_lines:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        record["task_id"] = task_id
                        for cb in self._callbacks:
                            await cb(task_id, record)

            await asyncio.sleep(self.poll_interval)

    def set_store(self, store: Any) -> None:
        self._store = store


def _count_lines(path: Path) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _read_lines(path: Path) -> list[str]:
    try:
        with open(path, encoding="utf-8") as f:
            return f.readlines()
    except OSError:
        return []
