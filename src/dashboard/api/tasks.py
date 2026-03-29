"""
训练任务 CRUD 路由。
"""
from __future__ import annotations

import copy
import json
import logging
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from ..core.dataset_service import build_data_config_dict
from ..core.eval_lock import check_can_start_eval, set_eval_in_progress
from ..core.global_gpu_slot import release as gpu_release
from ..core.global_gpu_slot import try_acquire as gpu_try_acquire
from ..core.scenario_registry import assert_detection
from src.evaluation import evaluate_checkpoint
from src.utils import merge_config

router = APIRouter(prefix="/api/tasks", tags=["tasks"])

_store = None
_manager = None
_eval_jobs: dict[str, dict[str, Any]] = {}
_eval_jobs_lock = threading.Lock()

logger = logging.getLogger("dashboard.tasks")


def init(store: Any, manager: Any) -> None:
    global _store, _manager
    _store = store
    _manager = manager


class TaskCreateRequest(BaseModel):
    project_id: str
    name: str
    model_config_path: str = "configs/models/retinanet.yaml"
    overrides: dict[str, Any] = {}


class ResumeRequest(BaseModel):
    overrides: dict[str, Any] = Field(default_factory=dict)
    """额外训练轮数：新任务 config.train.epochs = checkpoint 已完成轮数 + extra_epochs（不是「原任务计划 50 + 10」）。"""
    extra_epochs: int = 10


@router.get("")
def list_tasks(project_id: str | None = Query(None, description="仅列出该项目的任务")) -> list[dict[str, Any]]:
    return _store.list_tasks(project_id=project_id)


@router.get("/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    t = _store.get_task(task_id)
    if t is None:
        raise HTTPException(404, "任务不存在")
    return t


@router.post("/{task_id}/eval/start")
def start_eval(
    task_id: str,
    split: str = Query("test", description="test 或 val"),
    refresh: int = Query(0, ge=0, le=1, description="1=强制重新评估"),
) -> dict[str, Any]:
    """后台启动评估，返回后前端轮询 /eval/status 获取进度与结果。"""
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] not in ("completed", "stopped", "failed"):
        raise HTTPException(400, "仅支持对已完成、已停止或失败的任务进行评估")
    if split not in ("test", "val"):
        raise HTTPException(400, "split 仅支持 test 或 val")

    eval_metrics = task.get("eval_metrics") or {}
    cached = eval_metrics.get(split) if isinstance(eval_metrics, dict) else None
    if not refresh and cached:
        return {
            "started": False,
            "cached": True,
            "metrics": cached.get("metrics", cached),
            "evaluated_at": cached.get("evaluated_at"),
        }

    out_dir = Path(task["output_dir"])
    ckpt = out_dir / "best.pth"
    if not ckpt.exists():
        ckpt = out_dir / "last.pth"
    if not ckpt.exists():
        raise HTTPException(404, "尚无可用的 checkpoint（best.pth / last.pth）")

    check_can_start_eval(_store)

    with _eval_jobs_lock:
        if task_id in _eval_jobs and _eval_jobs[task_id].get("running"):
            raise HTTPException(409, "该任务已有评估在进行中")

    if not gpu_try_acquire("eval"):
        raise HTTPException(409, "GPU 正被占用，请稍后再试")

    log_path = out_dir / f"eval_{split}.log"
    with _eval_jobs_lock:
        _eval_jobs[task_id] = {
            "split": split,
            "log_path": str(log_path),
            "running": True,
            "metrics": None,
            "error": None,
        }

    def _run() -> None:
        set_eval_in_progress(True)
        try:
            log_file = open(log_path, "w", encoding="utf-8", buffering=1)
            log_file.write(f"[INFO] 开始在 {split} 集上评估，加载 checkpoint...\n")
            log_file.flush()
            handler = logging.StreamHandler(log_file)
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            _eval_logger = logging.getLogger("src.evaluation.evaluator")
            _eval_logger.addHandler(handler)
            try:
                config = task["config"]
                score_thr = config.get("eval", {}).get("score_threshold", 0.5)
                metrics = evaluate_checkpoint(
                    config, str(ckpt), split=split,
                    score_threshold=score_thr,
                    num_workers=_train_num_workers(config),
                    progress_file=log_file,
                )
                metrics_ser = _serialize_metrics(metrics)
                new_eval = dict(eval_metrics) if isinstance(eval_metrics, dict) else {}
                new_eval[split] = {"metrics": metrics_ser, "evaluated_at": datetime.now(timezone.utc).isoformat()}
                _store.update_task(task_id, eval_metrics=new_eval)
                with _eval_jobs_lock:
                    _eval_jobs[task_id]["metrics"] = metrics_ser
                    _eval_jobs[task_id]["error"] = None
            finally:
                _eval_logger.removeHandler(handler)
                log_file.close()
        except Exception as e:
            logger.exception("评估失败")
            with _eval_jobs_lock:
                if task_id in _eval_jobs:
                    _eval_jobs[task_id]["error"] = str(e)
                    _eval_jobs[task_id]["metrics"] = None
        finally:
            set_eval_in_progress(False)
            gpu_release("eval")
            _manager._start_next_queued()
            with _eval_jobs_lock:
                if task_id in _eval_jobs:
                    _eval_jobs[task_id]["running"] = False

    threading.Thread(target=_run, daemon=True).start()
    return {"started": True, "cached": False}


@router.get("/{task_id}/eval/status")
def get_eval_status(task_id: str) -> dict[str, Any]:
    """轮询评估进度，返回 log_lines、running、metrics、error。"""
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")

    with _eval_jobs_lock:
        job = _eval_jobs.get(task_id)
    if not job:
        return {"running": False, "log_lines": [], "metrics": None, "error": None}

    log_path = Path(job["log_path"])
    log_lines: list[str] = []
    if log_path.exists():
        with open(log_path, encoding="utf-8", errors="replace") as f:
            log_lines = [l.rstrip("\n") for l in f.readlines()[-200:]]

    return {
        "running": job.get("running", False),
        "log_lines": log_lines,
        "metrics": job.get("metrics"),
        "error": job.get("error"),
    }


@router.get("/{task_id}/eval")
def get_eval(
    task_id: str,
    split: str = Query("test", description="test 或 val"),
    refresh: int = Query(0, ge=0, le=1, description="1=强制重新评估"),
) -> dict[str, Any]:
    """对已完成/已停止任务在指定 split 上评估，支持缓存。"""
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] not in ("completed", "stopped", "failed"):
        raise HTTPException(400, "仅支持对已完成、已停止或失败的任务进行评估")

    if split not in ("test", "val"):
        raise HTTPException(400, "split 仅支持 test 或 val")

    eval_metrics = task.get("eval_metrics") or {}
    cached = eval_metrics.get(split) if isinstance(eval_metrics, dict) else None

    if not refresh and cached:
        return {
            "metrics": cached.get("metrics", cached),
            "cached": True,
            "evaluated_at": cached.get("evaluated_at"),
        }

    out_dir = Path(task["output_dir"])
    ckpt = out_dir / "best.pth"
    if not ckpt.exists():
        ckpt = out_dir / "last.pth"
    if not ckpt.exists():
        raise HTTPException(404, "尚无可用的 checkpoint（best.pth / last.pth）")

    check_can_start_eval(_store)
    if not gpu_try_acquire("eval"):
        raise HTTPException(409, "GPU 正被占用，请稍后再试")

    set_eval_in_progress(True)
    metrics: dict[str, Any] | None = None
    try:
        config = task["config"]
        score_thr = config.get("eval", {}).get("score_threshold", 0.5)
        metrics = evaluate_checkpoint(
            config, str(ckpt), split=split,
            score_threshold=score_thr,
            num_workers=_train_num_workers(config),
        )
    except Exception as e:
        raise HTTPException(500, f"评估失败: {e}") from e
    finally:
        set_eval_in_progress(False)
        gpu_release("eval")
        _manager._start_next_queued()

    if metrics is None:
        raise HTTPException(500, "评估无结果")

    # 转为 JSON 可序列化（per_class 中 AP 键为 float，需转 str）
    metrics_serializable = _serialize_metrics(metrics)

    new_eval = dict(eval_metrics) if isinstance(eval_metrics, dict) else {}
    new_eval[split] = {
        "metrics": metrics_serializable,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    _store.update_task(task_id, eval_metrics=new_eval)

    return {
        "metrics": metrics_serializable,
        "cached": False,
        "evaluated_at": new_eval[split]["evaluated_at"],
    }


def _train_num_workers(config: dict[str, Any]) -> int:
    nw = (config.get("train") or {}).get("num_workers", 8)
    try:
        n = int(nw)
    except (TypeError, ValueError):
        return 8
    return max(0, min(n, 64))


def _serialize_metrics(m: dict[str, Any]) -> dict[str, Any]:
    """将 metrics 转为 JSON 可序列化格式（处理 numpy/torch 标量）。"""

    def _default(obj: Any) -> Any:
        if hasattr(obj, "item"):
            return float(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    return json.loads(json.dumps(m, default=_default))


def _build_training_config(
    project_id: str,
    model_config_path: str,
    overrides: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = _manager.root
    proj = _store.get_project(project_id)
    if proj is None:
        raise HTTPException(404, "项目不存在")
    assert_detection(str(proj.get("task_type") or "detection"))
    cfg_path = root / model_config_path
    if not cfg_path.exists():
        raise HTTPException(400, f"配置文件不存在: {model_config_path}")
    with open(cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    data_cfg = build_data_config_dict(proj, root)
    config = merge_config(model_cfg, data_cfg)
    if overrides:
        _deep_update(config, overrides)
    return config, proj


@router.post("")
def create_task(req: TaskCreateRequest) -> dict[str, Any]:
    config, _proj = _build_training_config(
        req.project_id, req.model_config_path, req.overrides
    )
    root = _manager.root
    task_id_prefix = req.name.replace(" ", "_")[:20]
    short_id = uuid.uuid4().hex[:8]
    output_dir = str(
        root / "output" / "projects" / req.project_id / "runs" / f"{task_id_prefix}_{short_id}"
    )

    task = _store.create_task(
        project_id=req.project_id,
        name=req.name,
        config=config,
        model_config_path=req.model_config_path,
        output_dir=output_dir,
    )
    return task


@router.post("/{task_id}/resume")
def resume_task(task_id: str, req: ResumeRequest = Body(default=ResumeRequest())) -> dict[str, Any]:
    """基于既有任务创建一个“续训任务”，从其 checkpoint 继续训练。

    body: ``overrides`` 同创建任务；``extra_epochs`` 表示在 **当前 checkpoint 已完成轮数** 之上再训多少轮
    （总目标 epoch = checkpoint.epoch + 1 + extra_epochs，与早停提前结束时原 train.epochs 无关）。
    """
    root = _manager.root
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")

    if task["status"] not in ("completed", "stopped", "failed"):
        raise HTTPException(400, "仅支持对已结束的任务继续训练")

    out_dir = Path(task["output_dir"])
    best = out_dir / "best.pth"
    last = out_dir / "last.pth"
    if best.exists():
        ckpt = best
    elif last.exists():
        ckpt = last
    else:
        raise HTTPException(400, "尚无可用于继续训练的 checkpoint（best.pth / last.pth）")

    ckpt_epoch = 0
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        ckpt_epoch = int(state.get("epoch", 0))
    except Exception:
        pass
    # checkpoint 中 epoch 为刚结束那一轮的 0-based 索引；已完成轮数（1-based）= ckpt_epoch + 1
    completed_epochs = ckpt_epoch + 1

    base_name = task["name"] or "训练任务"
    new_name = f"{base_name} - 续训"
    task_id_prefix = new_name.replace(" ", "_")[:20]
    short_id = uuid.uuid4().hex[:8]
    pid = task.get("project_id")
    if not pid:
        raise HTTPException(400, "任务缺少 project_id，无法续训")
    new_output_dir = str(
        root / "output" / "projects" / pid / "runs" / f"{task_id_prefix}_{short_id}"
    )

    config = copy.deepcopy(task["config"])
    overrides = copy.deepcopy(req.overrides) if req.overrides else {}
    if isinstance(overrides.get("train"), dict) and "epochs" in overrides["train"]:
        # 忽略前端/旧客户端传入的 train.epochs，统一用 checkpoint + extra_epochs
        del overrides["train"]["epochs"]

    if overrides:
        _deep_update(config, overrides)

    extra = max(1, int(req.extra_epochs))
    config.setdefault("train", {})["epochs"] = completed_epochs + extra

    new_task = _store.create_task(
        project_id=str(pid),
        name=new_name,
        config=config,
        model_config_path=task["model_config_path"],
        output_dir=new_output_dir,
    )

    current_epoch = completed_epochs  # 与 checkpoint 一致：已完成轮数（下一轮将从 completed_epochs 的下一索引开始）

    _store.update_task(new_task["id"], resume_from=str(ckpt), current_epoch=current_epoch)
    return _store.get_task(new_task["id"])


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


class TaskUpdateRequest(BaseModel):
    """仅允许修改少数训练相关参数。"""
    train: dict[str, Any] | None = None
    optimizer: dict[str, Any] | None = None


@router.put("/queue-order")
def update_queue_order(req: QueueOrderRequest) -> dict[str, str]:
    for idx, tid in enumerate(req.task_ids, start=1):
        task = _store.get_task(tid)
        if task and task["status"] == "queued":
            _store.update_task(tid, queue_order=idx)
    return {"detail": "ok"}


@router.patch("/{task_id}")
def update_task(task_id: str, req: TaskUpdateRequest) -> dict[str, Any]:
    """更新未启动 / 排队任务的训练参数。"""
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] not in ("pending", "queued"):
        raise HTTPException(400, "仅支持修改等待中或排队中的任务")

    config = dict(task.get("config") or {})
    overrides: dict[str, Any] = {}
    if req.train is not None:
        overrides["train"] = req.train
    if req.optimizer is not None:
        overrides["optimizer"] = req.optimizer

    if overrides:
        _deep_update(config, overrides)

    # 同步 total_epochs，使前端「总 Epochs」显示与 config.train.epochs 一致
    total_epochs = config.get("train", {}).get("epochs", task.get("total_epochs"))
    updated = _store.update_task(task_id, config=config, total_epochs=total_epochs)
    return updated or task


@router.delete("/{task_id}")
def delete_task(task_id: str) -> dict[str, str]:
    task = _store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    if task["status"] in ("running", "queued"):
        _manager.stop_task(task_id)
        time.sleep(2)  # 等待进程释放文件句柄后再删目录

    output_dir = task.get("output_dir")
    if output_dir:
        out_path = Path(output_dir).resolve()
        if out_path.exists():
            for attempt in range(2):
                try:
                    shutil.rmtree(out_path)
                    break
                except OSError as e:
                    if attempt == 0:
                        time.sleep(1)
                    else:
                        logger.warning("删除任务目录失败 %s: %s", out_path, e)

    _store.delete_task(task_id)
    return {"detail": "已删除"}


def _deep_update(base: dict, overrides: dict) -> None:
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
