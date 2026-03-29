"""
训练 GPU 告警历史：读取 dashboard.sqlite 中 alerts 表，返回配置、可选清空。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..core.alert_registry import clear_alerts_jsonl, enrich_record_for_api, load_alert_config
from ..core.db import alerts_fetch_recent

logger = logging.getLogger("dashboard.alerts")

router = APIRouter(prefix="/api/alerts", tags=["alerts"])

_data_dir: Path | None = None


def init(data_dir: str | Path) -> None:
    global _data_dir
    _data_dir = Path(data_dir)


def _dir() -> Path:
    if _data_dir is None:
        raise RuntimeError("alerts.init 未调用")
    return _data_dir


def read_alerts_tail(limit: int, max_lines_from_file: int) -> list[dict[str, Any]]:
    records = alerts_fetch_recent(
        _dir(),
        limit=limit,
        max_scan=max_lines_from_file,
    )
    return [enrich_record_for_api(r) for r in records]


@router.get("/")
def list_alerts(
    limit: int = Query(200, ge=1, le=2000),
) -> dict[str, Any]:
    cfg = load_alert_config(_dir())
    max_lines = int(cfg.get("max_alert_lines", 10000))
    items = read_alerts_tail(limit=limit, max_lines_from_file=max_lines)
    return {"items": items, "count": len(items)}


@router.get("/config")
def get_alert_config() -> dict[str, Any]:
    return {"config": load_alert_config(_dir())}


@router.post("/clear")
def clear_alerts() -> dict[str, str]:
    """清空告警表（本机看板调试用）；与后台写入共用数据库锁。"""
    try:
        clear_alerts_jsonl(_dir() / "alerts.jsonl")
    except Exception as e:
        raise HTTPException(500, f"清空失败: {e}") from e
    return {"status": "ok"}
