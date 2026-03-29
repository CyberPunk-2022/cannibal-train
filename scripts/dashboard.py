"""
训练看板启动入口。
用法：python scripts/dashboard.py [--port 8080] [--host 0.0.0.0]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn
from uvicorn import Config, Server

import common

ROOT = common.setup_path()
from src.dashboard.app import create_app


def _run_server(server: Server, sockets: list | None = None) -> None:
    """启动 uvicorn Server。

    PyCharm / pydevd 会 patch ``asyncio.run``，且不接受 Python 3.12+ 的 ``loop_factory`` 参数；
    uvicorn 0.36+ 的 ``Server.run()`` 会传入 ``loop_factory=...``，导致调试时报错：
    ``TypeError: ... got an unexpected keyword argument 'loop_factory'``。
    此时退回为仅 ``asyncio.run(server.serve(...))``（默认事件循环，Windows 上与常规用法一致）。
    """
    try:
        server.run(sockets=sockets)
    except TypeError as e:
        msg = str(e)
        if "loop_factory" in msg or "unexpected keyword" in msg:
            asyncio.run(server.serve(sockets=sockets))
        else:
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="视觉训练看板（多项目目标检测）")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8003, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="开发模式自动重载")
    args = parser.parse_args()

    app = create_app(project_root=ROOT)

    print(f"\n  棉花异纤检测 · 训练看板")
    print(f"  http://{args.host}:{args.port}\n")

    # 与原先 uvicorn.run 一致：未传入 reload（--reload 仅占位，需改为 import 字符串才能用 uvicorn 热重载）
    config = Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    server = Server(config=config)
    _run_server(server)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C / 停止服务：asyncio 会先 CancelledError 再转 KeyboardInterrupt，属正常退出
        sys.exit(0)
    except asyncio.CancelledError:
        sys.exit(0)
