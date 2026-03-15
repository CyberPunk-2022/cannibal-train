"""
训练任务 CRUD 路由。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/tasks", tags=["tasks"])

_store = None
_manager = None


def init(store: Any, manager: Any) -> None:
    global _store, _manager
    _store = store
    _manager = manager


class TaskCreateRequest(BaseModel):
    name: str
    model_config_path: str = "configs/models/retinanet.yaml"
    overrides: dict[str, Any] = {}


@router.get("")
def list_tasks() -> list[dict[str, Any]]:
    return _store.list_tasks()


@router.get("/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    t = _store.get_task(task_id)
    if t is None:
        raise HTTPException(404, "任务不存在")
    return t


@router.post("")
def create_task(req: TaskCreateRequest) -> dict[str, Any]:
    import yaml

    root = _manager.root
    cfg_path = root / req.model_config_path
    if not cfg_path.exists():
        raise HTTPException(400, f"配置文件不存在: {req.model_config_path}")
    with open(cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    data_config_path = model_cfg.get("data_config", "configs/data/default.yaml")
    data_path = root / data_config_path
    if data_path.exists():
        with open(data_path, encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
    else:
        data_cfg = {}

    from src.utils import merge_config
    config = merge_config(model_cfg, data_cfg)

    if req.overrides:
        _deep_update(config, req.overrides)

    task_id_prefix = req.name.replace(" ", "_")[:20]
    import uuid
    short_id = uuid.uuid4().hex[:8]
    output_dir = str(root / "output" / "dashboard" / f"{task_id_prefix}_{short_id}")

    task = _store.create_task(
        name=req.name,
        config=config,
        model_config_path=req.model_config_path,
        output_dir=output_dir,
    )
    return task


@router.post("/{task_id}/stop")
def stop_task(task_id: str) -> dict[str, Any]:
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] == "queued":
        result = _store.update_task(task_id, status="pending", queue_order=0)
        return result or task
    result = _manager.stop_task(task_id)
    return result or task


class QueueOrderRequest(BaseModel):
    task_ids: list[str]


@router.put("/queue-order")
def update_queue_order(req: QueueOrderRequest) -> dict[str, str]:
    for idx, tid in enumerate(req.task_ids, start=1):
        task = _store.get_task(tid)
        if task and task["status"] == "queued":
            _store.update_task(tid, queue_order=idx)
    return {"detail": "ok"}


@router.delete("/{task_id}")
def delete_task(task_id: str) -> dict[str, str]:
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] in ("running", "queued"):
        _manager.stop_task(task_id)

    import shutil
    output_dir = task.get("output_dir")
    if output_dir:
        out_path = Path(output_dir)
        if out_path.exists():
            shutil.rmtree(out_path, ignore_errors=True)

    _store.delete_task(task_id)
    return {"detail": "已删除"}


def _deep_update(base: dict, overrides: dict) -> None:
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
