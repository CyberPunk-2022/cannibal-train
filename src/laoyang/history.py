"""Durable conversation and one-shot action decisions, shared with the MCP process."""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class History:
    def __init__(self, root: Path):
        self.path = root / "assistant.sqlite"

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions(
                    project TEXT PRIMARY KEY, sid TEXT NOT NULL, saved INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY, sid TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, status TEXT, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS conversation ON events(sid,id);
                CREATE TABLE IF NOT EXISTS source_index(
                    root TEXT, path TEXT, stamp TEXT, sha TEXT, PRIMARY KEY(root,path));
                CREATE TABLE IF NOT EXISTS memories(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL,
                    kind TEXT NOT NULL, summary TEXT NOT NULL, quote TEXT NOT NULL,
                    event INTEGER NOT NULL, created REAL NOT NULL, versions TEXT NOT NULL,
                    evidence TEXT NOT NULL, fingerprint TEXT NOT NULL, UNIQUE(project,fingerprint));
                CREATE INDEX IF NOT EXISTS project_memories ON memories(project,created DESC);
                UPDATE events SET status='expired' WHERE status IN ('waiting','approved');
                UPDATE events SET status='interrupted' WHERE status='running';
            """)

    def session(self, project, new=False):
        with self.connect() as db:
            if new:
                db.execute("DELETE FROM sessions WHERE project=?", (project,))
            db.execute("INSERT OR IGNORE INTO sessions(project,sid) VALUES(?,?)",
                       (project, "ly-" + uuid.uuid4().hex))
            return db.execute("SELECT sid,saved FROM sessions WHERE project=?", (project,)).fetchone()

    def saved(self, sid):
        with self.connect() as db:
            db.execute("UPDATE sessions SET saved=1 WHERE sid=?", (sid,))

    def add(self, sid, role, text, status=None):
        with self.connect() as db:
            return db.execute(
                "INSERT INTO events(sid,role,content,status,created) VALUES(?,?,?,?,?)",
                (sid, role, text, status, time.time()),
            ).lastrowid

    def recent(self, sid):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,role,content,status,created FROM events WHERE sid=? ORDER BY id DESC LIMIT 100",
                (sid,),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]

    def change(self, sid, event_id, old, new):
        with self.connect() as db:
            return db.execute("UPDATE events SET status=? WHERE sid=? AND id=? AND status=?",
                              (new, sid, event_id, old)).rowcount == 1

    def approve(self, sid, description, timeout=180):
        event = self.add(sid, "action", description, "waiting")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.connect() as db:
                status = db.execute("SELECT status FROM events WHERE id=?", (event,)).fetchone()[0]
            if status == "approved" and self.change(sid, event, "approved", "running"):
                return event
            if status != "waiting":
                break
            time.sleep(0.35)
        for status in ("waiting", "approved"):
            self.change(sid, event, status, "expired")
        raise ValueError("操作未获确认或已超时，不要再次提交")
