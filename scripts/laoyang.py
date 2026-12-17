"""Run the independent chat UI and dashboard gateway on loopback."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import common

ROOT = common.setup_path()


def main():
    parser = argparse.ArgumentParser(description="老杨 · 实验助手")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--dashboard-port", type=int, default=18003)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--state-dir", type=Path, default=ROOT / "output" / "laoyang")
    parser.add_argument("--dashboard-pid-file", type=Path, help="Only enable managed restart for this launcher PID")
    args = parser.parse_args()
    if args.port == args.dashboard_port:
        parser.error("助手和看板需要不同的端口")
    os.umask(0o077)
    import uvicorn

    from src.laoyang.app import create_app

    app = create_app(args.project_root.resolve(), args.state_dir.resolve(), args.dashboard_port,
                     args.dashboard_pid_file.resolve() if args.dashboard_pid_file else None)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
