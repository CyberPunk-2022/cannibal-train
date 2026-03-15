"""
指标查询路由：读取 JSONL 返回训练曲线数据，读取日志文件。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/metrics", tags=["metrics"])

_store = None


def init(store: Any) -> None:
    global _store
    _store = store


@router.get("/{task_id}")
def get_metrics(task_id: str) -> list[dict[str, Any]]:
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    from src.training.metrics_logger import MetricsLogger
    ml = MetricsLogger(task["metrics_log"])
    return ml.read_all()


@router.get("/{task_id}/log")
def get_log(task_id: str, tail: int = Query(200, ge=1, le=5000)) -> dict[str, Any]:
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    log_path = Path(task["train_log"])
    if not log_path.exists():
        return {"lines": [], "total": 0}
    with open(log_path, encoding="utf-8", errors="replace") as f:
        all_lines = f.readlines()
    return {
        "lines": [l.rstrip("\n") for l in all_lines[-tail:]],
        "total": len(all_lines),
    }
