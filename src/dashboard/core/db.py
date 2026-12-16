"""
看板持久化：SQLite（dashboard.sqlite），WAL。
projects 表 + tasks（含 project_id）+ alerts（含 project 维度）。
metrics.jsonl 仍在各任务 output_dir 下。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DASHBOARD_SQLITE_FILENAME = "dashboard.sqlite"

DEFAULT_PROJECT_ID = "a00000000001"
DEFAULT_PROJECT_NAME = "默认项目"
DEFAULT_PROJECT_SLUG = "default"

DASHBOARD_DB_LOCK = threading.Lock()


def dashboard_db_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / DASHBOARD_SQLITE_FILENAME


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path),
        timeout=30.0,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(cur: sqlite3.Cursor, table: str) -> set[str]:
    cur.execute(f"PRAGMA table_info({table})")
    return {str(r[1]) for r in cur.fetchall()}


def _ensure_schema(cur: sqlite3.Cursor) -> None:
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT NOT NULL UNIQUE,
            task_type TEXT NOT NULL DEFAULT 'detection',
            data_root TEXT NOT NULL,
            images_dir TEXT NOT NULL DEFAULT 'images',
            annotations_dir TEXT NOT NULL DEFAULT 'images',
            splits_dir TEXT NOT NULL DEFAULT 'splits',
            class_names_json TEXT NOT NULL DEFAULT '[]',
            split_ratio_json TEXT NOT NULL DEFAULT '[0.7, 0.2, 0.1]',
            split_seed INTEGER NOT NULL DEFAULT 42,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            model_config_path TEXT,
            config_json TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            metrics_log TEXT NOT NULL,
            train_log TEXT NOT NULL,
            created_at TEXT,
            started_at TEXT,
            finished_at TEXT,
            pid INTEGER,
            current_epoch INTEGER,
            total_epochs INTEGER,
            eval_metrics_json TEXT,
            queue_order INTEGER NOT NULL DEFAULT 0,
            resume_from TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id TEXT NOT NULL,
            ts TEXT,
            code INTEGER NOT NULL,
            code_slug TEXT NOT NULL,
            task_id TEXT,
            task_name TEXT,
            pid INTEGER,
            detail_json TEXT,
            project_id TEXT,
            project_name TEXT
        )
        """
    )


def _migrate_alerts_schema_if_needed(cur: sqlite3.Cursor, conn: sqlite3.Connection) -> None:
    cols = _table_columns(cur, "alerts")
    if not cols:
        return
    if "record_id" in cols and "payload" not in cols:
        return
    if "payload" not in cols:
        return

    cur.execute("SELECT id, payload FROM alerts ORDER BY id")
    rows = cur.fetchall()
    cur.execute("DROP TABLE alerts")
    cur.execute(
        """
        CREATE TABLE alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id TEXT NOT NULL,
            ts TEXT,
            code INTEGER NOT NULL,
            code_slug TEXT NOT NULL,
            task_id TEXT,
            task_name TEXT,
            pid INTEGER,
            detail_json TEXT,
            project_id TEXT,
            project_name TEXT
        )
        """
    )
    for _old_id, payload in rows:
        if not payload or not str(payload).strip():
            continue
        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        code_raw = obj.get("code")
        code_i: int
        if isinstance(code_raw, int):
            code_i = code_raw
        elif isinstance(code_raw, str) and code_raw.isdigit():
            code_i = int(code_raw)
        else:
            code_i = 0
        slug = obj.get("code_slug")
        if not isinstance(slug, str):
            slug = str(code_raw) if code_raw is not None else ""
        detail = obj.get("detail")
        detail_json = (
            json.dumps(detail, ensure_ascii=False) if isinstance(detail, dict) else None
        )
        cur.execute(
            """
            INSERT INTO alerts (
                record_id, ts, code, code_slug, task_id, task_name, pid, detail_json,
                project_id, project_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(obj.get("id", "")) or str(uuid.uuid4().hex[:16]),
                obj.get("ts") if isinstance(obj.get("ts"), str) else None,
                code_i,
                slug,
                str(obj["task_id"]) if obj.get("task_id") is not None and obj.get("task_id") != "" else None,
                obj.get("task_name") if isinstance(obj.get("task_name"), str) else None,
                int(obj["pid"]) if obj.get("pid") is not None else None,
                detail_json,
                str(obj["project_id"]) if obj.get("project_id") else None,
                obj.get("project_name") if isinstance(obj.get("project_name"), str) else None,
            ),
        )
    conn.commit()


def _migrate_tasks_projects_alerts_columns(cur: sqlite3.Cursor, conn: sqlite3.Connection) -> None:
    tcols = _table_columns(cur, "tasks")
    if "project_id" not in tcols:
        cur.execute("ALTER TABLE tasks ADD COLUMN project_id TEXT")
        tcols.add("project_id")
    if "resume_from" not in tcols:
        cur.execute("ALTER TABLE tasks ADD COLUMN resume_from TEXT")

    acols = _table_columns(cur, "alerts")
    if "project_id" not in acols:
        cur.execute("ALTER TABLE alerts ADD COLUMN project_id TEXT")
    if "project_name" not in acols:
        cur.execute("ALTER TABLE alerts ADD COLUMN project_name TEXT")

    conn.commit()

    cur.execute("SELECT COUNT(*) FROM projects")
    if cur.fetchone()[0] == 0:
        now = _now_iso()
        cur.execute(
            """
            INSERT INTO projects (
                id, name, slug, task_type, data_root, images_dir, annotations_dir,
                splits_dir, class_names_json, split_ratio_json, split_seed, created_at, updated_at
            ) VALUES (?, ?, ?, 'detection', 'data', 'images', 'images', 'splits',
                '[]', '[0.7, 0.2, 0.1]', 42, ?, ?)
            """,
            (DEFAULT_PROJECT_ID, DEFAULT_PROJECT_NAME, DEFAULT_PROJECT_SLUG, now, now),
        )
        conn.commit()

    cur.execute("UPDATE tasks SET project_id = ? WHERE project_id IS NULL OR project_id = ''", (DEFAULT_PROJECT_ID,))
    conn.commit()


def _row_to_project(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "task_type": row["task_type"],
        "data_root": row["data_root"],
        "images_dir": row["images_dir"],
        "annotations_dir": row["annotations_dir"],
        "splits_dir": row["splits_dir"],
        "class_names": json.loads(row["class_names_json"] or "[]"),
        "split_ratio": json.loads(row["split_ratio_json"] or "[0.7, 0.2, 0.1]"),
        "split_seed": int(row["split_seed"] or 42),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _project_to_columns(p: dict[str, Any]) -> dict[str, Any]:
    cn = p.get("class_names", [])
    sr = p.get("split_ratio", [0.7, 0.2, 0.1])
    return {
        "id": p["id"],
        "name": p["name"],
        "slug": p["slug"],
        "task_type": p.get("task_type", "detection"),
        "data_root": p["data_root"],
        "images_dir": p.get("images_dir", "images"),
        "annotations_dir": p.get("annotations_dir", "images"),
        "splits_dir": p.get("splits_dir", "splits"),
        "class_names_json": json.dumps(cn, ensure_ascii=False),
        "split_ratio_json": json.dumps(sr, ensure_ascii=False),
        "split_seed": int(p.get("split_seed", 42)),
        "created_at": p.get("created_at"),
        "updated_at": p.get("updated_at"),
    }


def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    cfg = d.pop("config_json", "{}")
    em = d.pop("eval_metrics_json", None)
    task: dict[str, Any] = {
        "id": d["id"],
        "project_id": d.get("project_id") or DEFAULT_PROJECT_ID,
        "name": d["name"],
        "status": d["status"],
        "model_config_path": d["model_config_path"] or "",
        "config": json.loads(cfg) if cfg else {},
        "output_dir": d["output_dir"],
        "metrics_log": d["metrics_log"],
        "train_log": d["train_log"],
        "created_at": d["created_at"],
        "started_at": d["started_at"],
        "finished_at": d["finished_at"],
        "pid": d["pid"],
        "current_epoch": d["current_epoch"] if d["current_epoch"] is not None else 0,
        "total_epochs": d["total_epochs"] if d["total_epochs"] is not None else 0,
        "eval_metrics": json.loads(em) if em else None,
        "queue_order": d["queue_order"] if d["queue_order"] is not None else 0,
        "resume_from": d.get("resume_from"),
    }
    return task


def _task_to_columns(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": task["id"],
        "project_id": task.get("project_id") or DEFAULT_PROJECT_ID,
        "name": task["name"],
        "status": task["status"],
        "model_config_path": task.get("model_config_path") or "",
        "config_json": json.dumps(task.get("config", {}), ensure_ascii=False),
        "output_dir": task["output_dir"],
        "metrics_log": task["metrics_log"],
        "train_log": task["train_log"],
        "created_at": task.get("created_at"),
        "started_at": task.get("started_at"),
        "finished_at": task.get("finished_at"),
        "pid": task.get("pid"),
        "current_epoch": task.get("current_epoch", 0),
        "total_epochs": task.get("total_epochs", 0),
        "eval_metrics_json": (
            json.dumps(task["eval_metrics"], ensure_ascii=False)
            if task.get("eval_metrics") is not None
            else None
        ),
        "queue_order": int(task.get("queue_order", 0)),
        "resume_from": task.get("resume_from"),
    }


def _migrate_legacy_json(data_dir: Path, db_path: Path) -> None:
    tasks_json = data_dir / "tasks.json"

    with _connect(db_path) as conn:
        cur = conn.cursor()
        n_tasks = cur.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        if n_tasks == 0 and tasks_json.is_file():
            try:
                raw = tasks_json.read_text(encoding="utf-8").strip()
                arr = json.loads(raw) if raw else []
            except (json.JSONDecodeError, OSError):
                arr = []
            if isinstance(arr, list):
                for t in arr:
                    if not isinstance(t, dict) or "id" not in t:
                        continue
                    t.setdefault("project_id", DEFAULT_PROJECT_ID)
                    cols = _task_to_columns(t)
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO tasks (
                            id, project_id, name, status, model_config_path, config_json,
                            output_dir, metrics_log, train_log,
                            created_at, started_at, finished_at, pid,
                            current_epoch, total_epochs, eval_metrics_json, queue_order,
                            resume_from
                        ) VALUES (
                            :id, :project_id, :name, :status, :model_config_path, :config_json,
                            :output_dir, :metrics_log, :train_log,
                            :created_at, :started_at, :finished_at, :pid,
                            :current_epoch, :total_epochs, :eval_metrics_json, :queue_order,
                            :resume_from
                        )
                        """,
                        cols,
                    )
                conn.commit()
                try:
                    tasks_json.rename(data_dir / "tasks.json.bak")
                except OSError:
                    pass

    legacy = data_dir / "alerts.jsonl"
    if legacy.is_file():
        _import_legacy_alerts(legacy, db_path)


def _import_legacy_alerts(source: Path, db_path: Path) -> None:
    """Import once, retaining even malformed records in the original backup."""
    from .alert_registry import LEGACY_SLUG_TO_ID

    try:
        with source.open("rb") as stream, _connect(db_path) as conn:
            cur = conn.cursor()
            ids = {row[0] for row in cur.execute("SELECT record_id FROM alerts")}
            for index, line in enumerate(stream):
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(record, dict) or "code" not in record:
                    continue
                record_id = str(record.get("id") or "").strip()
                if not record_id:
                    # Stable across retries if shutdown interrupted the rename.
                    record_id = uuid.uuid5(uuid.NAMESPACE_URL, f"alerts.jsonl/{index}/{line!r}").hex
                if record_id in ids:
                    continue
                record["id"] = record_id
                code = record["code"]
                if isinstance(code, str) and not code.isdigit():
                    record.setdefault("code_slug", code)
                    record["code"] = LEGACY_SLUG_TO_ID.get(code, 0)
                _insert_alert_row(cur, record)
                ids.add(record_id)
        # Only archive after the transaction commits. Do not overwrite an older backup.
        backup = source.with_suffix(".jsonl.bak")
        if backup.exists():
            backup = source.with_name(f"{source.name}.{uuid.uuid4().hex[:8]}.bak")
        source.rename(backup)
    except OSError:
        # Read-only directories can leave the source in place. Record IDs prevent duplicates.
        return


def _slugify(name: str) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "-", name.strip().lower(), flags=re.UNICODE)
    s = s.strip("-") or "project"
    return s[:48]


class TaskStore:
    """SQLite：projects + tasks + alerts。"""

    def __init__(self, data_dir: str | Path, project_root: str | Path | None = None) -> None:
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._root = Path(project_root) if project_root is not None else self._dir.parent.parent
        self._db_path = dashboard_db_path(self._dir)
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                _ensure_schema(cur)
                conn.commit()
                _migrate_alerts_schema_if_needed(cur, conn)
                _migrate_tasks_projects_alerts_columns(cur, conn)
            _migrate_legacy_json(self._dir, self._db_path)

    @property
    def data_dir(self) -> Path:
        return self._dir

    @property
    def project_root(self) -> Path:
        return self._root

    @property
    def db_path(self) -> Path:
        return self._db_path

    # ---- projects ----

    def list_projects(self) -> list[dict[str, Any]]:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT * FROM projects ORDER BY created_at DESC, id DESC")
                return [_row_to_project(r) for r in cur.fetchall()]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
                row = cur.fetchone()
                return _row_to_project(row) if row else None

    def create_project(
        self,
        *,
        name: str,
        slug: str | None = None,
        task_type: str = "detection",
        data_root: str | None = None,
        images_dir: str = "images",
        annotations_dir: str = "images",
        splits_dir: str = "splits",
        class_names: list[str] | None = None,
        split_ratio: list[float] | None = None,
        split_seed: int = 42,
    ) -> dict[str, Any]:
        pid = uuid.uuid4().hex[:12]
        sl = slug.strip() if slug else _slugify(name)
        if data_root is None:
            data_root = f"data/projects/{pid}"
        now = _now_iso()
        proj: dict[str, Any] = {
            "id": pid,
            "name": name.strip(),
            "slug": sl,
            "task_type": task_type,
            "data_root": data_root,
            "images_dir": images_dir,
            "annotations_dir": annotations_dir,
            "splits_dir": splits_dir,
            "class_names": class_names or [],
            "split_ratio": split_ratio or [0.7, 0.2, 0.1],
            "split_seed": split_seed,
            "created_at": now,
            "updated_at": now,
        }
        cols = _project_to_columns(proj)
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO projects (
                        id, name, slug, task_type, data_root, images_dir, annotations_dir,
                        splits_dir, class_names_json, split_ratio_json, split_seed,
                        created_at, updated_at
                    ) VALUES (
                        :id, :name, :slug, :task_type, :data_root, :images_dir, :annotations_dir,
                        :splits_dir, :class_names_json, :split_ratio_json, :split_seed,
                        :created_at, :updated_at
                    )
                    """,
                    cols,
                )
                conn.commit()
        abs_root = (self._root / data_root).resolve()
        abs_root.mkdir(parents=True, exist_ok=True)
        return proj

    def update_project(self, project_id: str, **fields: Any) -> dict[str, Any] | None:
        p = self.get_project(project_id)
        if p is None:
            return None
        if "class_names" in fields:
            p["class_names"] = fields["class_names"]
        if "split_ratio" in fields:
            p["split_ratio"] = fields["split_ratio"]
        if "split_seed" in fields:
            p["split_seed"] = int(fields["split_seed"])
        if "name" in fields:
            p["name"] = str(fields["name"])
        if "slug" in fields and fields["slug"]:
            p["slug"] = str(fields["slug"])
        if "data_root" in fields:
            p["data_root"] = str(fields["data_root"])
        if "images_dir" in fields:
            p["images_dir"] = str(fields["images_dir"])
        if "annotations_dir" in fields:
            p["annotations_dir"] = str(fields["annotations_dir"])
        if "splits_dir" in fields:
            p["splits_dir"] = str(fields["splits_dir"])
        if "task_type" in fields:
            p["task_type"] = str(fields["task_type"])
        p["updated_at"] = _now_iso()
        cols = _project_to_columns(p)
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    UPDATE projects SET
                        name=:name, slug=:slug, task_type=:task_type, data_root=:data_root,
                        images_dir=:images_dir, annotations_dir=:annotations_dir,
                        splits_dir=:splits_dir, class_names_json=:class_names_json,
                        split_ratio_json=:split_ratio_json, split_seed=:split_seed,
                        created_at=:created_at, updated_at=:updated_at
                    WHERE id=:id
                    """,
                    cols,
                )
                conn.commit()
        return p

    def delete_project(self, project_id: str) -> bool:
        if project_id == DEFAULT_PROJECT_ID:
            return False
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT COUNT(*) FROM tasks WHERE project_id = ?", (project_id,)
                )
                if cur.fetchone()[0] > 0:
                    return False
                cur.execute("DELETE FROM projects WHERE id = ?", (project_id,))
                conn.commit()
                return cur.rowcount > 0

    # ---- tasks ----

    def list_tasks(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                if project_id:
                    cur.execute(
                        "SELECT * FROM tasks WHERE project_id = ? ORDER BY created_at DESC, id DESC",
                        (project_id,),
                    )
                else:
                    cur.execute("SELECT * FROM tasks ORDER BY created_at DESC, id DESC")
                return [_row_to_task(r) for r in cur.fetchall()]

    def list_queued_tasks_global(self) -> list[dict[str, Any]]:
        """跨项目排队任务，按 queue_order、created_at 排序（供调度器）。"""
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT * FROM tasks WHERE status = 'queued'")
                rows = [_row_to_task(r) for r in cur.fetchall()]
        rows.sort(key=lambda t: (t.get("queue_order", 0), t.get("created_at", "")))
        return rows

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
                row = cur.fetchone()
                return _row_to_task(row) if row else None

    def create_task(
        self,
        *,
        project_id: str,
        name: str,
        config: dict[str, Any],
        model_config_path: str,
        output_dir: str,
        resume_from: str | None = None,
        current_epoch: int = 0,
    ) -> dict[str, Any]:
        task: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "project_id": project_id,
            "name": name,
            "status": "pending",
            "model_config_path": model_config_path,
            "config": config,
            "output_dir": output_dir,
            "metrics_log": str(Path(output_dir) / "metrics.jsonl"),
            "train_log": str(Path(output_dir) / "train.log"),
            "created_at": _now_iso(),
            "started_at": None,
            "finished_at": None,
            "pid": None,
            "current_epoch": current_epoch,
            "total_epochs": config.get("train", {}).get("epochs", 50),
            "eval_metrics": None,
            "queue_order": 0,
            "resume_from": resume_from,
        }
        cols = _task_to_columns(task)
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO tasks (
                        id, project_id, name, status, model_config_path, config_json,
                        output_dir, metrics_log, train_log,
                        created_at, started_at, finished_at, pid,
                        current_epoch, total_epochs, eval_metrics_json, queue_order,
                        resume_from
                    ) VALUES (
                        :id, :project_id, :name, :status, :model_config_path, :config_json,
                        :output_dir, :metrics_log, :train_log,
                        :created_at, :started_at, :finished_at, :pid,
                        :current_epoch, :total_epochs, :eval_metrics_json, :queue_order,
                        :resume_from
                    )
                    """,
                    cols,
                )
                conn.commit()
        return task

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                t = _row_to_task(row)
                t.update(fields)
                cols = _task_to_columns(t)
                cur.execute(
                    """
                    UPDATE tasks SET
                        project_id=:project_id, name=:name, status=:status,
                        model_config_path=:model_config_path, config_json=:config_json,
                        output_dir=:output_dir, metrics_log=:metrics_log, train_log=:train_log,
                        created_at=:created_at, started_at=:started_at, finished_at=:finished_at,
                        pid=:pid, current_epoch=:current_epoch, total_epochs=:total_epochs,
                        eval_metrics_json=:eval_metrics_json, queue_order=:queue_order,
                        resume_from=:resume_from
                    WHERE id=:id
                    """,
                    cols,
                )
                conn.commit()
                return t

    def delete_task(self, task_id: str) -> bool:
        with DASHBOARD_DB_LOCK:
            with _connect(self._db_path) as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                conn.commit()
                return cur.rowcount > 0


def _alert_row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    detail: Any = None
    dj = row["detail_json"]
    if dj:
        try:
            detail = json.loads(dj)
        except (json.JSONDecodeError, TypeError):
            detail = None
    rec: dict[str, Any] = {
        "id": row["record_id"],
        "ts": row["ts"],
        "code": row["code"],
        "code_slug": row["code_slug"],
        "task_id": row["task_id"],
        "task_name": row["task_name"],
        "pid": row["pid"],
        "detail": detail,
    }
    keys = row.keys()
    if "project_id" in keys and row["project_id"] is not None:
        rec["project_id"] = row["project_id"]
    if "project_name" in keys and row["project_name"] is not None:
        rec["project_name"] = row["project_name"]
    return rec


def _insert_alert_row(cur: sqlite3.Cursor, record: dict[str, Any]) -> None:
    record_id = str(record.get("id", "")).strip() or uuid.uuid4().hex[:16]
    ts = record.get("ts") if isinstance(record.get("ts"), str) else None
    code_raw = record.get("code", 0)
    if isinstance(code_raw, int):
        code_i = code_raw
    elif isinstance(code_raw, str) and code_raw.isdigit():
        code_i = int(code_raw)
    else:
        code_i = 0
    slug = record.get("code_slug")
    code_slug = slug if isinstance(slug, str) else ""
    task_id = record.get("task_id")
    task_id_s = str(task_id) if task_id is not None and task_id != "" else None
    tn = record.get("task_name")
    task_name = tn if isinstance(tn, str) else None
    pid_v = record.get("pid")
    pid_i: int | None
    if pid_v is None:
        pid_i = None
    else:
        try:
            pid_i = int(pid_v)
        except (TypeError, ValueError):
            pid_i = None
    detail = record.get("detail")
    detail_json = (
        json.dumps(detail, ensure_ascii=False) if isinstance(detail, dict) else None
    )
    proj_id = record.get("project_id")
    proj_id_s = str(proj_id) if proj_id else None
    pn = record.get("project_name")
    project_name = pn if isinstance(pn, str) else None
    cur.execute(
        """
        INSERT INTO alerts (
            record_id, ts, code, code_slug, task_id, task_name, pid, detail_json,
            project_id, project_name
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record_id,
            ts,
            code_i,
            code_slug,
            task_id_s,
            task_name,
            pid_i,
            detail_json,
            proj_id_s,
            project_name,
        ),
    )


def alerts_insert_record(
    data_dir: str | Path,
    record: dict[str, Any],
    *,
    max_keep: int,
) -> None:
    db_path = dashboard_db_path(data_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with DASHBOARD_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.cursor()
            _ensure_schema(cur)
            _insert_alert_row(cur, record)
            conn.commit()
            cur.execute("SELECT COUNT(*) FROM alerts")
            total = cur.fetchone()[0]
            if total > max_keep:
                cur.execute(
                    """
                    DELETE FROM alerts WHERE id NOT IN (
                        SELECT id FROM alerts ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (max_keep,),
                )
                conn.commit()


def alerts_clear(data_dir: str | Path) -> None:
    db_path = dashboard_db_path(data_dir)
    with DASHBOARD_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.cursor()
            _ensure_schema(cur)
            cur.execute("DELETE FROM alerts")
            conn.commit()


def alerts_fetch_recent(
    data_dir: str | Path,
    *,
    limit: int,
    max_scan: int,
) -> list[dict[str, Any]]:
    db_path = dashboard_db_path(data_dir)
    if not db_path.is_file():
        return []
    fetch_n = max(1, max_scan)
    want = max(1, limit)
    with DASHBOARD_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT record_id, ts, code, code_slug, task_id, task_name, pid, detail_json,
                       project_id, project_name
                FROM alerts ORDER BY id DESC LIMIT ?
                """,
                (fetch_n,),
            )
            rows = cur.fetchall()
    out = [_alert_row_to_record(r) for r in rows]
    return out[:want]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
