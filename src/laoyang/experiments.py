"""Evidence from the dashboard and the training process, independent of torch."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

THRESHOLDS = ("ap_score_threshold", "operating_score_threshold", "operating_iou_threshold")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def imported(task):
    info = (task.get("config") or {}).get("history_import") or {}
    # Resumed children may inherit the parent's import block.
    return info if info.get("task_id") and info["task_id"] == task["id"] else {}


def curve(root, task):
    """Use an explicit stop flag and last recorded improvement, never infer from the budget."""
    path = task.get("metrics_log")
    if not path:
        return {}
    last, best = {}, None
    try:
        source = (root / path).resolve()
        source.relative_to((root / "output").resolve())
        if not source.is_file():
            return {}
        with source.open("rb") as stream:
            # Bound I/O for large histories. A truncated best epoch is unknown.
            if source.stat().st_size > 262144:
                stream.seek(-262144, 2)
                stream.readline()
            for line in stream:
                try:
                    point = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(point, dict) and "epoch" in point:
                    last = point
                    if point.get("is_best") is True:
                        best = point["epoch"]
    except (OSError, ValueError, RuntimeError):
        return {}
    if not last:
        return {}
    return {"best_loss_epoch": best, **{k: last.get(k) for k in (
        "epoch", "early_stopped", "no_improve_count", "val_loss", "best_val_loss", "train_loss")}}


def protocol(task, split):
    cfg = task.get("config") or {}
    entry = (task.get("eval_metrics") or {}).get(split) or {}
    metrics = entry.get("metrics") or {}
    hashes = cfg.get("split_hashes") or {}
    per_class = metrics.get("per_class") or []
    return {
        "classes": cfg.get("class_names"), "data_root": cfg.get("data_root"),
        "train_hash": hashes.get("train"), "eval_hash": hashes.get(split),
        "metrics_version": metrics.get("metrics_version"),
        **{k: metrics.get(k) for k in THRESHOLDS},
        "gt": [[c.get("class"), c.get("num_gt")] for c in per_class if isinstance(c, dict)] or None,
        "historical": bool(entry.get("historical") or not entry.get("input_key")),
    }


def summary(root: Path, task):
    cfg = task.get("config") or {}
    result = {k: task.get(k) for k in ("id", "name", "status", "current_epoch", "total_epochs", "created_at")}
    result["model"] = (cfg.get("model") or {}).get("name")
    result["splits"] = cfg.get("split_hashes")
    result["classes"] = cfg.get("class_names")
    result["config_source"] = imported(task).get("config_source", "task")
    result["patience"] = (cfg.get("train") or {}).get("early_stop_patience")
    result["curve"] = curve(root, task)
    for split in ("val", "test"):
        entry = (task.get("eval_metrics") or {}).get(split)
        if entry:
            metrics = entry.get("metrics") or {}
            result[split] = {k: metrics.get(k) for k in ("mAP", "AP50", "precision", "recall", "metrics_version")}
            result[split]["historical"] = bool(entry.get("historical") or not entry.get("input_key"))
    return result


def compare(tasks, split="val"):
    """Never pool even known threshold or ground truth differences. Unknowns are descriptive only."""
    groups, values, protocols = {}, {}, {}
    missing, historical = set(), 0
    for task in tasks:
        cfg = task.get("config") or {}
        entry = (task.get("eval_metrics") or {}).get(split) or {}
        score = (entry.get("metrics") or {}).get("mAP")
        if type(score) not in (float, int) or not math.isfinite(score):
            continue
        p = protocol(task, split)
        historical += int(p["historical"])
        missing.update(k for k, v in p.items() if k != "gt" and (v is None or v == "" or v == []))
        pid = digest(p)[:12]
        protocols[pid] = p
        source = imported(task).get("config_source", "task")
        # Keep sweeps and resumed runs separate even when the model names coincide.
        key = digest([p, source, task.get("resume_from"), *(
            cfg.get(k) for k in ("model", "train", "optimizer", "scheduler", "eval", "split_seed", "split_ratio")
        )])[:12]
        if key not in groups:
            model = cfg.get("model") or {}
            groups[key] = {
                "model": model.get("name"), "protocol": pid, "config": key, "config_source": source,
                "example": task["id"], "latest": task.get("created_at"),
                "image_size": model.get("image_size"),
                "template": Path(task.get("model_config_path") or "").name,
                "runs": [],
            }
            values[key] = []
        values[key].append(score)
        if len(groups[key]["runs"]) < 12:
            groups[key]["runs"].append(task["id"])
    for key, group in groups.items():
        series = values[key]
        group.update(n=len(series), mean_mAP=round(statistics.mean(series), 6),
                     sample_sd=round(statistics.stdev(series), 6) if len(series) > 1 else None,
                     range=[min(series), max(series)])
    count = sum(len(series) for series in values.values())
    return {"split": split, "selected": len(tasks), "evaluated": count, "historical": historical,
            "missing": sorted(missing), "protocol_count": len(protocols),
            "scope": "无可用指标" if not count else (
                "仅描述趋势，不能严格排名或归因" if missing or historical or len(protocols) != 1
                else "已记录的划分和评估口径一致，仍需检查训练变量"),
            "protocols": protocols, "groups": list(groups.values())}


def page(report, offset=0, size=8):
    groups = report["groups"][max(0, offset):max(0, offset)+size]
    ids = {group["protocol"] for group in groups}
    return {**report, "group_count": len(report["groups"]), "groups": groups,
            "protocols": {k: v for k, v in report["protocols"].items() if k in ids}}


def overview(root, tasks, project, task_id=""):
    classes = project.get("class_names")
    selected = [t for t in tasks if classes and (t.get("config") or {}).get("class_names") == classes]
    report = page(compare(selected), size=5)
    stops, recent = Counter(), []
    evidence = {}
    for task in tasks:
        log = curve(root, task)
        evidence[task["id"]] = digest([task.get("config"), task.get("eval_metrics"), task.get("status"),
                                       task.get("current_epoch"), log])
        cfg = task.get("config") or {}
        if not classes or cfg.get("class_names") != classes:
            continue
        stops["early_stopped" if log.get("early_stopped") is True else
              "no_stop_flag" if log.get("early_stopped") is False else "unknown"] += 1
        if len(recent) < 8:
            recent.append({"id": task["id"], "name": task.get("name"), "status": task.get("status"),
                           "budget": task.get("total_epochs"), "epoch": log.get("epoch", task.get("current_epoch")),
                           "best_loss_epoch": log.get("best_loss_epoch"), "early_stopped": log.get("early_stopped"),
                           "no_improve_count": log.get("no_improve_count"),
                           "patience": (cfg.get("train") or {}).get("early_stop_patience"),
                           "val_mAP": (((task.get("eval_metrics") or {}).get("val") or {}).get("metrics") or {}).get("mAP")})
    focus = next((summary(root, t) for t in tasks if t["id"] == task_id), None)
    return {"registered": len(tasks), "status": dict(Counter(t.get("status") for t in tasks)),
            "same_class_order": len(selected), "other_or_unknown": len(tasks)-len(selected),
            "imported_same_classes": sum(bool(imported(t)) for t in selected), "stop_flags": dict(stops),
            "recent_same_classes": recent, "validation": report, "focus": focus}, evidence
