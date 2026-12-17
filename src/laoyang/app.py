"""Loopback UI gateway. Assistant requests never pass through the training backend."""
from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr
from starlette.background import BackgroundTask
from websockets.asyncio.client import connect

from . import memory
from .agent import Assistant

STATIC = Path(__file__).resolve().parents[1] / "dashboard/static"


class Turn(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    task_id: str = Field(default="", pattern=r"^[a-zA-Z0-9_-]{0,80}$")


class Key(BaseModel):
    key: SecretStr


class Decision(BaseModel):
    approve: bool


def create_app(root: Path, state: Path, dashboard_port: int, pid_file: Path | None = None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    assistant = Assistant(root, state, dashboard_port, pid_file)
    upstream = f"http://127.0.0.1:{dashboard_port}"

    @app.middleware("http")
    async def guard(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"} or (
            origin and urlsplit(origin).netloc != request.headers["host"]
        ):
            return JSONResponse({"detail": "只允许本机同源访问"}, status_code=403)
        chat = request.url.path.startswith("/laoyang/")
        if chat and request.method != "GET" and request.headers.get("x-laoyang") != "1":
            return JSONResponse({"detail": "无效请求"}, status_code=403)
        response = await call_next(request)
        if chat:
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.post("/laoyang/key")
    def configure(body: Key):
        with assistant.lock:
            if assistant.active:
                raise HTTPException(409, "请等待当前对话结束")
            assistant.key = body.key.get_secret_value().strip()
        return {"configured": bool(assistant.key)}

    @app.get("/laoyang/{project}")
    def status(project: str):
        return assistant.snapshot(project)

    @app.get("/laoyang/{project}/knowledge")
    def knowledge(project: str):
        if not project.isascii() or not project.replace("-", "").replace("_", "").isalnum() or len(project) > 80:
            raise HTTPException(400, "无效项目")
        return assistant.knowledge(project)

    @app.post("/laoyang/{project}/forget/{item}")
    def forget(project: str, item: int):
        if not memory.forget(assistant.history, project, item):
            raise HTTPException(404, "未找到该项目记忆")
        return {"forgotten": True}

    @app.get("/laoyang/{project}/stream")
    async def stream(project: str):
        return StreamingResponse(assistant.stream(project), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    @app.post("/laoyang/{project}/send")
    def send(project: str, turn: Turn):
        if not turn.text.strip():
            raise HTTPException(400, "请输入消息")
        if not project.isascii() or not project.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(400, "请先选择项目")
        assistant.submit(project, turn.text.strip(), turn.task_id)
        return assistant.snapshot(project)

    @app.post("/laoyang/{project}/new")
    def new_chat(project: str):
        with assistant.lock:
            if project in assistant.active:
                raise HTTPException(409, "请等待本轮结束")
            assistant.history.session(project, new=True)
            return assistant.snapshot(project)

    @app.post("/laoyang/{project}/stop")
    def stop(project: str):
        assistant.cancel(project)
        return assistant.snapshot(project)

    @app.post("/laoyang/{project}/action/{event}")
    def decide(project: str, event: int, choice: Decision):
        sid, _ = assistant.history.session(project)
        if not assistant.history.change(sid, event, "waiting", "approved" if choice.approve else "rejected"):
            raise HTTPException(409, "操作已处理或过期")
        return assistant.snapshot(project)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC))

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PATCH", "PUT", "DELETE"])
    async def forward(request: Request, path: str):
        headers = {k: v for k, v in request.headers.items() if k in {"content-type", "content-length", "accept"}}
        client = httpx.AsyncClient(timeout=600, trust_env=False)
        try:
            req = client.build_request(request.method, upstream + request.url.path,
                                       params=request.query_params.multi_items(), headers=headers,
                                       content=request.stream() if request.method != "GET" else None)
            reply = await client.send(req, stream=True)
        except httpx.TransportError:
            await client.aclose()
            raise HTTPException(503, "训练看板暂不可用，老杨仍然在线") from None

        async def done():
            await reply.aclose()
            await client.aclose()

        return StreamingResponse(reply.aiter_bytes(), status_code=reply.status_code,
                                 media_type=reply.headers.get("content-type"), background=BackgroundTask(done))

    @app.websocket("/ws/{task_id}")
    async def metrics(ws: WebSocket, task_id: str):
        if urlsplit(ws.headers.get("origin", "")).netloc != ws.headers["host"]:
            await ws.close()
            return
        await ws.accept()
        try:
            async with connect(f"ws://127.0.0.1:{dashboard_port}/ws/{task_id}") as upstream_ws:
                async def receive():
                    async for message in ws.iter_text():
                        await upstream_ws.send(message)

                async def transmit():
                    async for message in upstream_ws:
                        await ws.send_text(message)

                pair = [asyncio.create_task(receive()), asyncio.create_task(transmit())]
                try:
                    await asyncio.wait(pair, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in pair:
                        task.cancel()
                    await asyncio.gather(*pair, return_exceptions=True)
        except OSError:
            await ws.close(code=1013)

    return app
