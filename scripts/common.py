"""
脚本公共模块：项目根路径与 sys.path 初始化。
各脚本在 import src 前需先调用 setup_path()。
"""
from __future__ import annotations

import sys
from pathlib import Path


def setup_path() -> Path:
    """
    将项目根目录加入 sys.path（若尚未加入），并返回根路径。
    应在任何 from src.xxx 之前调用。
    """
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
