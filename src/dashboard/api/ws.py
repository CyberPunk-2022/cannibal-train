"""
WebSocket 端点：向前端实时推送训练指标和日志。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

_connections: dict[str, list[WebSocket]] = {}


async def broadcast(task_id: str, data: dict[str, Any]) -> None:
    """向订阅了某任务的所有 WebSocket 连接推送数据。"""
    dead: list[WebSocket] = []
    for ws in _connections.get(task_id, []):
        try:
            await ws.send_text(json.dumps(data, ensure_ascii=False))
        except Exception:
            dead.append(ws)
    for ws in dead:
        _connections.get(task_id, []).remove(ws) if ws in _connections.get(task_id, []) else None


@router.websocket("/ws/{task_id}")
async def ws_task(ws: WebSocket, task_id: str) -> None:
    await ws.accept()
    _connections.setdefault(task_id, []).append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        conns = _connections.get(task_id, [])
        if ws in conns:
            conns.remove(ws)
