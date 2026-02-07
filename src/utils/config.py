"""
脚本用配置工具：合并模型/训练 YAML 与数据 YAML。
"""
from __future__ import annotations


def merge_config(primary_cfg: dict, data_cfg: dict) -> dict:
    """
    合并「主配置」（如模型/训练 YAML）与数据配置，primary_cfg 优先。
    会删除结果中的 data_config 键（仅作引用用）。
    """
    merged = dict(data_cfg)
    merged.update(primary_cfg)
    if "data_config" in primary_cfg:
        del merged["data_config"]
    return merged
