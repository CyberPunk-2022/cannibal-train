"""
项目数据集：扫描 LabelMe 矩形标注中的类别频次、触发划分。
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_generate_splits():
    path = _REPO_ROOT / "scripts" / "generate_splits.py"
    spec = importlib.util.spec_from_file_location("dashboard_gen_splits", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_splits


def scan_labelme_class_counts(
    data_root: Path,
    annotations_dir: str,
) -> list[tuple[str, int]]:
    """
    遍历 annotations_dir 下 .json，统计 rectangle 的 label 出现次数。
    返回 [(label, count), ...] 按 count 降序。
    """
    data_root = data_root.resolve()
    ann_dir = (data_root / annotations_dir).resolve()
    if not ann_dir.is_dir():
        return []

    counts: Counter[str] = Counter()
    for jp in ann_dir.rglob("*.json"):
        try:
            with open(jp, encoding="utf-8") as f:
                raw = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        shapes = raw.get("shapes") or []
        if not isinstance(shapes, list):
            continue
        for sh in shapes:
            if not isinstance(sh, dict):
                continue
            if sh.get("shape_type") != "rectangle":
                continue
            lab = sh.get("label")
            if isinstance(lab, str) and lab.strip():
                counts[lab.strip()] += 1

    return counts.most_common()


def class_names_from_scan(data_root: Path, annotations_dir: str) -> list[str]:
    return [name for name, _ in scan_labelme_class_counts(data_root, annotations_dir)]


def run_project_split(
    *,
    data_root: Path,
    annotations_dir: str,
    splits_dir: str,
    split_ratio: list[float],
    split_seed: int,
) -> dict[str, Any]:
    """写入 train/val/test.txt；返回各 split 样本数。"""
    generate_splits = _load_generate_splits()
    generate_splits(
        str(data_root),
        annotations_dir,
        splits_dir,
        split_ratio,
        split_seed,
    )
    out: dict[str, Any] = {"splits_dir": splits_dir, "counts": {}}
    for split in ("train", "val", "test"):
        p = data_root / splits_dir / f"{split}.txt"
        if p.is_file():
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out["counts"][split] = len(lines)
        else:
            out["counts"][split] = 0
    return out


def sanitize_upload_relative_path(name: str | None) -> Path | None:
    """
    将客户端上传的相对路径规范为 Path，拒绝 .. 与绝对路径。
    返回 None 表示非法。
    """
    if not name or not isinstance(name, str):
        return None
    name = name.replace("\\", "/").strip()
    if name.startswith("/") or ":" in name[:3]:
        return None
    parts: list[str] = []
    for p in Path(name).parts:
        if p in ("..", ""):
            return None
        if p == ".":
            continue
        parts.append(p)
    if not parts:
        return None
    return Path(*parts)


def assert_path_under_data_root(data_root_abs: Path, dest_abs: Path) -> None:
    """确保 dest_abs 在 data_root_abs 之下（防止路径穿越）。"""
    data_root_abs = data_root_abs.resolve()
    dest_abs = dest_abs.resolve()
    dest_abs.relative_to(data_root_abs)


def build_data_config_dict(project: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """合并为与 configs/data/default.yaml 同结构的 dict（路径相对 project_root）。"""
    dr = project["data_root"]
    root = project_root.resolve()
    data_abs = (root / dr).resolve()
    try:
        rel_root = str(data_abs.relative_to(root))
    except ValueError:
        rel_root = dr
    return {
        "data_root": rel_root,
        "images_dir": project.get("images_dir", "images"),
        "annotations_dir": project.get("annotations_dir", "images"),
        "splits_dir": project.get("splits_dir", "splits"),
        "class_names": list(project.get("class_names") or []),
        "split_ratio": list(project.get("split_ratio") or [0.7, 0.2, 0.1]),
        "split_seed": int(project.get("split_seed", 42)),
    }
