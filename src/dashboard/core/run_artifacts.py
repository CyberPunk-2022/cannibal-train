"""Keep the inputs used by a dashboard run independent of project re-splits."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from .db import TaskStore

# Project splitting and snapshot creation share the same single-worker dashboard.
split_lock = threading.RLock()


def split_directory(root: Path, config: dict) -> Path:
    return (root / config.get("data_root", "data") / config.get("splits_dir", "splits")).resolve()


def snapshot_splits(root: Path, config: dict, output_dir: str) -> dict:
    """Copy manifests only. An absolute splits_dir works with data_root / splits_dir."""
    with split_lock:
        src = split_directory(root, config)
        dst = (Path(output_dir) / "splits").resolve()
        expected = config.get("split_hashes") or {}
        hashes = {}
        for split in ("train", "val", "test"):
            source = src / f"{split}.txt"
            if not source.is_file():
                if split in expected:
                    raise ValueError(f"任务的 {split} 划分文件已丢失")
                continue
            content = source.read_bytes()
            hashes[split] = hashlib.sha256(content).hexdigest()
            if expected and hashes[split] != expected.get(split):
                raise ValueError(f"任务的 {split} 划分文件已被修改")
            if src != dst:
                dst.mkdir(parents=True, exist_ok=True)
                (dst / source.name).write_bytes(content)
        if src == dst or not hashes:
            # Pending tasks can be created before a project's first split.
            return config
        return {**config, "splits_dir": str(dst), "split_hashes": hashes}


def preserve_existing_splits(store: TaskStore, project: dict) -> None:
    """Before replacing shared lists, pin legacy runs still pointing at them."""
    root = store.project_root
    shared = split_directory(root, project)
    for task in store.list_tasks(project_id=project["id"]):
        config = task["config"]
        if config.get("split_hashes") or split_directory(root, config) != shared:
            continue
        pinned = snapshot_splits(root, config, task["output_dir"])
        if pinned is not config:
            store.update_task(task["id"], config=pinned)


def checkpoint_for(task: dict) -> Path:
    out = Path(task["output_dir"])
    best = out / "best.pth"
    return best if best.is_file() else out / "last.pth"


def evaluation_key(root: Path, config: dict[str, Any], ckpt: Path, split: str) -> str:
    """Invalidate old metrics if a manifest, model, checkpoint or threshold changes."""
    path = split_directory(root, config) / f"{split}.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    hashes = config.get("split_hashes")
    if hashes and digest != hashes.get(split):
        raise ValueError(f"任务的 {split} 划分文件已被修改，请恢复原始清单")
    stat = ckpt.stat()
    inputs = [
        split, digest, config.get("data_root"), config.get("class_names"),
        config.get("model"), config.get("eval"), ckpt.name, stat.st_size, stat.st_mtime_ns,
    ]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
