import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.dashboard.core.db import DEFAULT_PROJECT_ID, TaskStore, alerts_fetch_recent


class DashboardSeedTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def open_store(self):
        return TaskStore(self.root / "dashboard", project_root=self.root)

    def test_empty_store_gets_one_neutral_project(self):
        for _ in range(2):
            project, = self.open_store().list_projects()
            self.assertEqual(project["id"], DEFAULT_PROJECT_ID)
            self.assertEqual(project["name"], "默认项目")
            self.assertEqual(project["slug"], "default")

    def test_reopen_keeps_existing_name_slug_and_tasks(self):
        store = self.open_store()
        store.update_project(DEFAULT_PROJECT_ID, name="User project", slug="custom")
        task = store.create_task(
            project_id=DEFAULT_PROJECT_ID, name="run", config={},
            model_config_path="", output_dir=str(self.root / "run"),
        )
        reopened = self.open_store()
        project, = reopened.list_projects()
        self.assertEqual((project["name"], project["slug"]), ("User project", "custom"))
        self.assertEqual(reopened.get_task(task["id"])["project_id"], project["id"])

    def test_legacy_alerts_are_imported_once_and_backed_up_verbatim(self):
        folder = self.root / "dashboard"
        folder.mkdir()
        source = folder / "alerts.jsonl"
        content = (
            b'{"id":"abc","code":"TRN_GPU_IDLE","pid":42}\n'
            b'{"code":1002,"detail":{"count":2}}\n'
            b'{"partial":'
        )
        for _ in range(2):
            source.write_bytes(content)
            self.open_store()
            self.assertEqual((folder / "alerts.jsonl.bak").read_bytes(), content)
            rows = alerts_fetch_recent(folder, limit=10, max_scan=10)
            self.assertEqual([row["code"] for row in rows], [1002, 1001])
            self.assertEqual(rows[0]["detail"], {"count": 2})
            self.assertEqual(rows[1]["pid"], 42)
            self.assertEqual(rows[1]["code_slug"], "TRN_GPU_IDLE")
