"""
训练看板启动入口。
用法：python scripts/dashboard.py [--port 8080] [--host 0.0.0.0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import common
ROOT = common.setup_path()


def main() -> None:
    parser = argparse.ArgumentParser(description="棉花异纤检测 - 训练看板")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8003, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="开发模式自动重载")
    args = parser.parse_args()

    import uvicorn
    from src.dashboard.app import create_app

    app = create_app(project_root=ROOT)

    print(f"\n  棉花异纤检测 · 训练看板")
    print(f"  http://{args.host}:{args.port}\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
