"""Local companion tests. No API key, GPU or actual training process is needed."""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from src.dashboard.core.db import DEFAULT_PROJECT_ID, TaskStore

try:
    from src.laoyang.agent import Assistant
    from src.laoyang.app import create_app
    from src.laoyang.tools import Tools
except ModuleNotFoundError as exc:
    if exc.name not in ("deepseek_harness", "websockets", "websockets.asyncio"):
        raise
    raise unittest.SkipTest("Install requirements-assistant.txt to run companion tests") from exc


class LaoyangTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.state = self.root / "assistant"
        self.agent = Assistant(self.root, self.state, 18003, None)
        self.history = self.agent.history
        self.sid, _ = self.history.session(DEFAULT_PROJECT_ID)
        self.tools = Tools(DEFAULT_PROJECT_ID, self.sid, self.root, self.state, 18003)
        self.url = "/laoyang/" + DEFAULT_PROJECT_ID

    def test_project_history_and_key_are_separate_from_dashboard(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
            with TestClient(create_app(self.root, self.state, 18003)) as client:
                self.assertEqual(client.post("/laoyang/key", json={"key": "invalid"}).status_code, 403)
                client.headers.update({"X-Laoyang": "1"})
                self.assertEqual(client.post(self.url + "/send", json={"text": "hello"}).status_code, 409)
                response = client.post("/laoyang/key", json={"key": "local-sample"})
                self.assertEqual(response.json(), {"configured": True})
                self.assertNotIn("local-sample", client.get(self.url).text)
                self.history.add(self.sid, "assistant", "hello")
                self.assertEqual(client.get("/laoyang/other").json()["events"], [])
                self.assertEqual(client.get(self.url, headers={"Origin": "https://example.org"}).status_code, 403)
            with TestClient(create_app(self.root, self.state, 18003)) as client:
                saved = client.get(self.url).json()
                self.assertFalse(saved["configured"])
                self.assertEqual(saved["events"][0]["content"], "hello")
                self.assertEqual(client.get("/").status_code, 200)
                self.assertIn("Laoyang.js", client.get("/").text)

    def test_tool_requires_an_explicit_matching_decision(self):
        data = {"name": "small", "model_config_path": "configs/models/demo.yaml", "epochs": 3, "batch_size": 2}
        templates = [{"path": data["model_config_path"]}]
        with patch.object(self.tools, "request", side_effect=[templates, {"id": "abc", "status": "pending"}]) as api:
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(self.tools.call, "create_task", data)
                for _ in range(100):
                    events = self.history.recent(self.sid)
                    if events:
                        break
                    time.sleep(0.01)
                event = events[0]
                self.assertEqual(event["status"], "waiting")
                self.assertEqual(api.call_count, 1)
                self.assertFalse(self.history.change("other", event["id"], "waiting", "approved"))
                self.assertTrue(self.history.change(self.sid, event["id"], "waiting", "approved"))
                self.assertFalse(self.history.change(self.sid, event["id"], "waiting", "approved"))
                self.assertEqual(result.result(timeout=3)["status"], "pending")
            self.assertEqual(api.call_count, 2)
            self.assertEqual(api.call_args.args[1]["project_id"], DEFAULT_PROJECT_ID)
            self.assertEqual(self.history.recent(self.sid)[-1]["status"], "done")

    def test_reject_prevents_tool_execution(self):
        perform = Mock()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.tools.action, "stop", perform)
            for _ in range(100):
                events = self.history.recent(self.sid)
                if events:
                    break
                time.sleep(0.01)
            self.assertTrue(self.history.change(self.sid, events[0]["id"], "waiting", "rejected"))
            with self.assertRaises(ValueError):
                future.result(timeout=3)
        perform.assert_not_called()
        self.assertEqual(self.history.recent(self.sid)[0]["status"], "rejected")

    def test_expired_and_interrupted_decisions_cannot_be_reused(self):
        with self.assertRaises(ValueError):
            self.history.approve(self.sid, "test", timeout=0)
        self.assertEqual(self.history.recent(self.sid)[0]["status"], "expired")
        event = self.history.add(self.sid, "action", "old", "waiting")
        self.history.initialize()
        self.assertFalse(self.history.change(self.sid, event, "waiting", "approved"))

    def test_online_results_are_scoped_even_if_the_backend_ignores_filters(self):
        tasks = [{"id": "a", "project_id": DEFAULT_PROJECT_ID}, {"id": "b", "project_id": "other"}]
        with patch.object(self.tools, "request", return_value=tasks):
            result = self.tools.list_experiments()
            self.assertEqual([run["id"] for run in result["runs"]], ["a"])
            with self.assertRaises(ValueError):
                self.tools.manage_task("b", "stop")

    def test_offline_history_stays_scoped(self):
        store = TaskStore(self.root / "output/dashboard", project_root=self.root)
        for project in (DEFAULT_PROJECT_ID, "other"):
            store.create_task(project_id=project, name="experiment", config={}, model_config_path="",
                              output_dir=str(self.root / "output" / project))
        with patch.object(self.tools, "request", side_effect=httpx.ConnectError("offline")):
            self.assertEqual(self.tools.list_experiments()["total"], 1)
            with self.assertRaises(ValueError):
                self.tools.inspect_run(store.list_tasks("other")[0]["id"])

    def test_approved_edit_checks_for_conflicts_and_keeps_backup(self):
        model = self.root / "src/models/example.py"
        model.parent.mkdir(parents=True)
        model.write_text("layers = 2\n")
        path = "src/models/example.py"
        with (
            patch.object(self.tools, "sources", return_value=[path]),
            patch.object(self.tools, "idle"),
            patch.object(self.tools.history, "approve", return_value=-1),
        ):
            edit = self.tools.propose_edit(path, "layers = 2", "layers = 4")
            self.assertEqual(model.read_text(), "layers = 4\n")
            self.assertEqual((self.state / edit["backup"]).read_text(), "layers = 2\n")
            with self.assertRaises(ValueError):
                self.tools.propose_edit(path, "layers = 2", "layers = 3")
            with self.assertRaises(ValueError):
                self.tools.read_code("../other")

    def test_stream_delivers_prefixes_before_completion_and_resets_on_retry(self):
        async def test():
            file = self.state / "live.txt"
            self.agent.active["test"] = {"file": file}
            stream = self.agent.stream("test")
            for text, expected, reset in [("你", "你", True), ("你好", "好", False), ("重试", "重试", True)]:
                file.write_text(text)
                frame = await anext(stream)
                self.assertEqual(json.loads(frame.removeprefix("data: ")), {"reset": reset, "text": expected})
            self.agent.active.clear()
            self.assertIn("event: done", await anext(stream))
        asyncio.run(test())
