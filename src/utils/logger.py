"""
统一日志配置：脚本入口调用 init_logging()，各模块用 get_logger(__name__) 打日志。
"""
from __future__ import annotations

import logging
import sys
from typing import Any


def init_logging(
    level: int | str = logging.INFO,
    format_string: str | None = None,
    stream: Any = sys.stderr,
) -> None:
    """配置根 logger，供脚本入口调用。"""
    if format_string is None:
        format_string = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(
        level=level,
        format=format_string,
        datefmt=datefmt,
        stream=stream,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """获取模块用 logger，建议 name=__name__。"""
    return logging.getLogger(name)
