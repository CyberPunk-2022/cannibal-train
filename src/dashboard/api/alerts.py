"""
训练 GPU 告警历史：读取 alerts.jsonl，返回配置、可选清空。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from ..core.alert_registry import clear_alerts_jsonl, enrich_record_for_api, load_alert_config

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
    path = _dir() / "alerts.jsonl"
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError as e:
        logger.warning("读取 alerts.jsonl 失败: %s", e)
        return []
    tail = lines[-max(1, max_lines_from_file) :]
    records: list[dict[str, Any]] = []
    for line in tail:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    records.reverse()
    tail = records[: max(1, limit)]
    return [enrich_record_for_api(r) for r in tail]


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
    """清空告警文件（本机看板调试用）；与后台写入共用锁。"""
    path = _dir() / "alerts.jsonl"
    try:
        clear_alerts_jsonl(path)
    except OSError as e:
        raise HTTPException(500, f"清空失败: {e}") from e
    return {"status": "ok"}
