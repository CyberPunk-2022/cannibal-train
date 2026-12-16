from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.dashboard.core.db import DEFAULT_PROJECT_ID, TaskStore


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
