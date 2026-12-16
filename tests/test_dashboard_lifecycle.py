"""Exercise the real scheduler and API against a disposable, CPU-only worker."""
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.dashboard.api import tasks
from src.dashboard.app import create_app
from src.dashboard.core import global_gpu_slot as slot
from src.dashboard.core.db import DEFAULT_PROJECT_ID


class DashboardLifecycleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "scripts/train.py"
        self.script.parent.mkdir()
        self.script.write_text(
            "import time, pathlib, sys\n"
            "done = pathlib.Path(sys.argv[2]).parent / 'done'\n"
            "for i in range(1000):\n"
            "    if done.exists(): break\n"
            "    time.sleep(0.01)\n"
        )
        self.client = TestClient(create_app(self.root))
        self.manager = tasks._manager
        self.store = self.manager.store
        guard = patch("src.dashboard.core.manager.iter_before_train_alerts", return_value=[])
        guard.start()
        self.addCleanup(guard.stop)
        self.addCleanup(self.cleanup_workers)

    def cleanup_workers(self):
        with self.manager.lock:
            for task in self.store.list_queued_tasks_global():
                self.manager.stop_task(task["id"])
            watchers = list(self.manager._watchers.values())
            for proc in self.manager._procs.values():
                proc.kill()
        for watcher in watchers:
            watcher.join(5)
        self.assertIsNone(slot.current_holder())

    def create(self, name):
        return self.store.create_task(
            project_id=DEFAULT_PROJECT_ID, name=name, config={}, model_config_path="",
            output_dir=str(self.root / name),
        )["id"]

    def post(self, task, action="start"):
        response = self.client.post(f"/api/tasks/{task}/{action}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["status"]

    def wait_for(self, task, status):
        for _ in range(250):
            if self.store.get_task(task)["status"] == status:
                return
            time.sleep(0.02)
        self.fail(f"{task} did not reach {status}")

    def test_queue_releases_on_completion_and_cancel_removes_waiter(self):
        a, b, c = map(self.create, "abc")
        self.assertEqual(self.post(a), "running")
        self.assertEqual(self.post(b), "queued")
        self.assertEqual(self.post(c), "queued")
        self.assertEqual(self.post(b, "stop"), "pending")
        (self.root / "a/done").touch()
        self.wait_for(c, "running")
        self.assertEqual(self.store.get_task(a)["status"], "completed")
        self.assertEqual(self.store.get_task(b)["status"], "pending")
        self.assertEqual(self.client.post(f"/api/tasks/{a}/start").status_code, 409)
        self.assertEqual(self.post(c, "stop"), "stopped")

    def test_parallel_submissions_start_one_worker(self):
        ids = list(map(self.create, "abcd"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            states = list(pool.map(self.post, ids))
        self.assertCountEqual(states, ["running", "queued", "queued", "queued"])
        self.assertEqual(len(self.manager._procs), 1)

    def test_evaluation_holds_slot_without_rejecting_training(self):
        a = self.create("a")
        self.assertTrue(slot.try_acquire("eval"))
        try:
            self.assertEqual(self.post(a), "queued")
        finally:
            slot.release("eval")
        self.manager.dispatch()
        self.wait_for(a, "running")

    def test_restart_only_stops_verified_worker_then_advances_queue(self):
        a, b = map(self.create, "ab")
        row = self.store.get_task(a)
        config = self.root / "a/run_config.yaml"
        proc = subprocess.Popen([
            sys.executable, str(self.script), "--config", str(config),
            "--metrics-log", row["metrics_log"],
        ])
        try:
            self.store.update_task(a, status="running", pid=proc.pid)
            self.manager.reconcile()
            self.assertEqual(self.post(b), "queued")
            self.assertEqual(self.post(a, "stop"), "stopped")
            self.assertIsNotNone(proc.poll())
            self.wait_for(b, "running")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def test_mismatched_pid_cannot_be_stopped_or_deleted(self):
        a = self.create("a")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
        try:
            self.store.update_task(a, status="running", pid=proc.pid)
            self.assertEqual(self.client.post(f"/api/tasks/{a}/stop").status_code, 409)
            self.assertEqual(self.client.delete(f"/api/tasks/{a}").status_code, 409)
            self.assertIsNone(proc.poll())
            self.assertEqual(self.store.get_task(a)["status"], "running")
        finally:
            proc.kill()
            proc.wait()
