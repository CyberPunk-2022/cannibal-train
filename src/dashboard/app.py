"""
FastAPI 应用入口：组装路由、初始化核心服务、挂载静态文件。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .core.db import TaskStore
from .core.manager import TaskConflict, TaskManager
from .core.monitor import MetricsMonitor
from .core.alert_definitions import register_builtin_alerts
from .core.alert_monitor import AlertMonitor
from .core.alert_registry import load_alert_config
from .api import tasks as tasks_api
from .api import metrics as metrics_api
from .api import ws as ws_api
from .api import inference as inference_api
from .api import alerts as alerts_api


STATIC_DIR = Path(__file__).parent / "static"


def create_app(project_root: str | Path, data_dir: str | Path | None = None) -> FastAPI:
    root = Path(project_root)
    if data_dir is None:
        data_dir = root / "output" / "dashboard"

    register_builtin_alerts()

    data_path = Path(data_dir)
    store = TaskStore(data_path, project_root=root)
    manager = TaskManager(store, root)
    monitor = MetricsMonitor(poll_interval=1.5)
    monitor.set_store(store)
    alert_monitor = AlertMonitor(data_path, store, load_alert_config(data_path))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        async def on_metrics(task_id: str, record: dict[str, Any]) -> None:
            store.update_task(task_id, current_epoch=record.get("epoch", 0))
            await ws_api.broadcast(task_id, {"type": "metrics", "data": record})

        monitor.on_new_metrics(on_metrics)

        def _on_auto_start(task_id: str, metrics_log: str) -> None:
            monitor.watch(task_id, metrics_log)

        manager.on_task_started(_on_auto_start)

        for t in store.list_tasks():
            if t["status"] == "running":
                monitor.watch(t["id"], t["metrics_log"])

        manager.reconcile()
        manager.start_orphan_checker(interval=10)

        await monitor.start()
        await alert_monitor.start()
        yield
        await alert_monitor.stop()
        await monitor.stop()
        manager.cleanup()

    app = FastAPI(title="视觉训练看板", lifespan=lifespan)

    from .api import projects as projects_api

    tasks_api.init(store, manager)
    projects_api.init(store)
    metrics_api.init(store)
    inference_api.init(store, root, manager)
    alerts_api.init(data_path)

    app.include_router(projects_api.router)
    app.include_router(tasks_api.router)
    app.include_router(metrics_api.router)
    app.include_router(ws_api.router)
    app.include_router(inference_api.router)
    app.include_router(alerts_api.router)

    @app.post("/api/tasks/{task_id}/start")
    def start_task(task_id: str) -> dict[str, Any]:
        try:
            result = manager.start_task(task_id)
        except TaskConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        if result is None:
            raise HTTPException(404, "任务不存在")
        return result

    @app.get("/api/configs")
    def list_configs() -> list[dict[str, Any]]:
        configs_dir = root / "configs" / "models"
        results: list[dict[str, Any]] = []
        if configs_dir.exists():
            for f in sorted(configs_dir.glob("*.yaml")):
                item: dict[str, Any] = {
                    "path": f.relative_to(root).as_posix(),
                    "name": f.stem,
                }
                try:
                    with open(f, encoding="utf-8") as fp:
                        cfg = yaml.safe_load(fp) or {}
                    train = cfg.get("train", {})
                    opt = cfg.get("optimizer", {})
                    mdl = cfg.get("model", {})
                    ev = cfg.get("eval") or {}
                    item["defaults"] = {
                        "epochs": train.get("epochs", 50),
                        "batch_size": train.get("batch_size", 16),
                        "num_workers": train.get("num_workers", 8),
                        "lr": str(opt.get("lr", 1e-4)),
                        "weight_decay": str(opt.get("weight_decay", 1e-4)),
                        "image_size": mdl.get("image_size", [640, 640]),
                        "amp": train.get("amp", True),
                        "ap_score_threshold": ev.get("ap_score_threshold", 0.001),
                        "operating_score_threshold": ev.get("operating_score_threshold", ev.get("score_threshold", 0.25)),
                    }
                except Exception:
                    item["defaults"] = {}
                results.append(item)
        return results

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app
