"""Per-turn context. Only the guide is human maintained. No training dependencies."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .experiments import digest, overview

SKILLS = {
    "experiment-analysis": "实验对比、分组和统计",
    "training-diagnosis": "训练曲线、早停和过拟合诊断",
    "model-research": "读源码、定位结构与损失函数",
    "ablation-design": "消融、对照与重复实验方案",
    "training-execution": "任务创建、训练、续训与评估操作",
    "paper-assistant": "论文表格、证据引用与局限",
}


def skill(name):
    if name not in SKILLS:
        raise ValueError("请选择已注册的技能")
    return (Path(__file__).parent / "skills" / name / "SKILL.md").read_text(encoding="utf-8")


def guide(state, project):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", project):
        raise ValueError("无效的项目编号")
    path = state / "projects" / project / "PROJECT.md"
    if not path.is_file() or any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        return ""
    with path.open(encoding="utf-8") as stream:
        return stream.read(4000)


def dataset(root, project):
    data = (root / (project.get("data_root") or "data")).resolve()
    directory = (data / (project.get("splits_dir") or "splits")).resolve()
    manifests = {}
    metadata = hashlib.sha256()
    # Files only contribute to the local revision. Never send filenames or annotations.
    for split in ("train", "val", "test"):
        path = directory / f"{split}.txt"
        if not path.is_file() or path.is_symlink():
            continue
        sha = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for raw in stream:
                sha.update(raw)
                if raw.strip():
                    count += 1
        manifests[split] = {"count": count, "sha256": sha.hexdigest()}
    for dirname in sorted({project.get(k) or "images" for k in ("images_dir", "annotations_dir")}):
        folder = (data / dirname).resolve()
        if not folder.is_relative_to(data) or not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".json", ".png", ".jpeg", ".jpg", ".bmp", ".tif", ".tiff", ".webp"}:
                continue
            if not path.is_symlink() and path.is_file():
                stat = path.stat()
                metadata.update(str((str(path.relative_to(data)), stat.st_size, stat.st_mtime_ns)).encode())
    inputs = {k: project.get(k) for k in ("data_root", "images_dir", "annotations_dir", "splits_dir",
                                         "class_names", "split_ratio", "split_seed")}
    return manifests, digest([inputs, manifests, metadata.hexdigest()]) if manifests else None


def code_index(tools):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tools.root), *args],
                                       stderr=subprocess.DEVNULL, timeout=5).decode().strip()

    head = git("rev-parse", "HEAD")
    files = sorted(tools.sources())
    changed = set(git("diff", "--name-only", "-z", "HEAD", "--", *tools.SOURCE_PATHS).split("\0"))
    changed.update(git("ls-files", "-z", "--others", "--exclude-standard", "--", *tools.SOURCE_PATHS).split("\0"))
    # Cache only digests in the assistant database and rehash edits, including untracked code.
    index, updates = {}, []
    with tools.history.connect() as db:
        cached = {r["path"]: r for r in db.execute("SELECT * FROM source_index WHERE root=?", (str(tools.root),))}
        for name in files:
            path = tools.root / name
            stat = path.stat()
            stamp = f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"
            if name in cached and cached[name]["stamp"] == stamp:
                value = cached[name]["sha"]
            else:
                with path.open("rb") as stream:
                    value = hashlib.file_digest(stream, "sha256").hexdigest()
                updates.append((str(tools.root), name, stamp, value))
            index[name] = value
        db.executemany("INSERT OR REPLACE INTO source_index(root,path,stamp,sha) VALUES(?,?,?,?)", updates)
    modified = sorted(changed.intersection(files))
    return {"head": head[:12], "indexed": len(index), "local_changes": len(modified),
            "examples": modified[:6]}, digest([head, index])


@dataclass
class Snapshot:
    facts: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    manual: str = ""

    def prompt(self, memories):
        # Keep complete provenance locally. Bound the context supplied to DSH.
        return json.dumps({"项目手册": self.manual, "实时快照": self.facts, "项目记忆": memories},
                          ensure_ascii=False, default=str)


def build(tools, task_id=""):
    snap = Snapshot()
    missing = []
    snap.facts = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "unavailable": missing}
    errors = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
              sqlite3.Error, subprocess.SubprocessError, httpx.HTTPError)
    try:
        snap.manual = guide(tools.state, tools.project)
        snap.versions["guide"] = digest(snap.manual)
    except errors:
        missing.append("项目手册")
    try:
        project = tools.project_record()
        snap.facts["project"] = {k: project.get(k) for k in ("name", "task_type", "class_names", "split_ratio",
                                                              "split_seed", "images_dir", "annotations_dir", "splits_dir")}
    except errors:
        project = {}
        missing.append("项目配置")
    if project:
        try:
            manifests, revision = dataset(tools.root, project)
            snap.facts["current_manifests"] = manifests
            if revision:
                snap.versions["dataset"] = revision
            if len(manifests) != 3:
                missing.append("部分当前划分清单")
        except errors:
            missing.append("当前数据集")
    try:
        snap.facts["source"], snap.versions["code"] = code_index(tools)
    except errors:
        missing.append("代码索引")
    try:
        snap.facts["experiments"], snap.evidence = overview(tools.root, tools.rows(), project, task_id)
        current = snap.facts.get("current_manifests", {})
        for protocol in snap.facts["experiments"]["validation"]["protocols"].values():
            for split, key in (("train", "train_hash"), ("val", "eval_hash")):
                sha = current.get(split, {}).get("sha256")
                protocol[split + "_matches_current"] = (
                    sha == protocol[key] if sha and protocol[key] else None
                )
    except errors:
        missing.append("实验记录")
    snap.facts["revision"] = {k: v[:12] for k, v in snap.versions.items()}
    return snap
