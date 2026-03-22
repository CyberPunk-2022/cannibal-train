"""
基于本地 JSON 文件的任务持久化层。
tasks.json 存储所有任务的元数据列表，每次写入时整体覆盖。
轻量级实现，适用于单机看板场景。
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TaskStore:
    """线程安全的 JSON 文件任务存储。"""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file = self._dir / "tasks.json"
        self._lock = threading.Lock()
        if not self._file.exists():
            self._save([])

    @property
    def data_dir(self) -> Path:
        """看板数据目录（tasks.json、alerts.jsonl 所在目录）。"""
        return self._dir

    # ---- 内部读写 ----

    def _load(self) -> list[dict[str, Any]]:
        try:
            with open(self._file, encoding="utf-8") as f:
                raw = f.read().strip()
                if not raw:
                    return []
                return json.loads(raw)
        except (json.JSONDecodeError, OSError):
            self._save([])  # 损坏时修复为空列表
            return []

    def _save(self, tasks: list[dict[str, Any]]) -> None:
        tmp = self._file.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False, indent=2)
        tmp.replace(self._file)

    # ---- 公开 API ----

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._load()

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            for t in self._load():
                if t["id"] == task_id:
                    return t
        return None

    def create_task(self, *, name: str, config: dict[str, Any],
                    model_config_path: str, output_dir: str) -> dict[str, Any]:
        task: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "name": name,
            "status": "pending",
            "model_config_path": model_config_path,
            "config": config,
            "output_dir": output_dir,
            "metrics_log": str(Path(output_dir) / "metrics.jsonl"),
            "train_log": str(Path(output_dir) / "train.log"),
            "created_at": _now_iso(),
            "started_at": None,
            "finished_at": None,
            "pid": None,
            "current_epoch": 0,
            "total_epochs": config.get("train", {}).get("epochs", 50),
            "eval_metrics": None,
            "queue_order": 0,
        }
        with self._lock:
            tasks = self._load()
            tasks.insert(0, task)
            self._save(tasks)
        return task

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            tasks = self._load()
            for t in tasks:
                if t["id"] == task_id:
                    t.update(fields)
                    self._save(tasks)
                    return t
        return None

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            tasks = self._load()
            before = len(tasks)
            tasks = [t for t in tasks if t["id"] != task_id]
            if len(tasks) < before:
                self._save(tasks)
                return True
        return False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
