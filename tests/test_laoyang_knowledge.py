"""Synthetic projects only. No external API, GPU or private dataset required."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

try:
    from src.laoyang import context, experiments, memory
    from src.laoyang.agent import Assistant
    from src.laoyang.app import create_app
    from src.laoyang.tools import Tools
except ModuleNotFoundError as exc:
    if exc.name not in ("deepseek_harness", "websockets", "websockets.asyncio"):
        raise
    raise unittest.SkipTest("Install requirements-assistant.txt to run companion tests") from exc


def run_data(key, score=0.3):
    return {
        "id": key, "project_id": "demo", "current_epoch": 4, "total_epochs": 30,
        "config": {"class_names": ["box", "bag"], "data_root": "data",
                   "split_hashes": {"train": "one", "val": "two"},
                   "model": {"name": "example", "width": 12}, "train": {"early_stop_patience": 2}},
        "status": "completed", "eval_metrics": {"val": {
            "input_key": "key", "metrics": {"mAP": score, "metrics_version": 2, "ap_score_threshold": 0.001,
                                            "operating_iou_threshold": 0.5, "operating_score_threshold": 0.25}}},
    }


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.state = self.root / "private"
        self.agent = Assistant(self.root, self.state, 1, None)
        self.history = self.agent.history
        self.tools = Tools("demo", "", **self.agent.context)
        self.project = {"id": "demo", "class_names": ["box", "bag"]}
        self.manual = self.state / "projects/demo/PROJECT.md"
        self.manual.parent.mkdir(parents=True)
        self.manual.write_text("demo reference")
        self.splits = self.root / "data/splits"
        self.splits.mkdir(parents=True)
        for split in ("train", "val", "test"):
            (self.splits / (split+".txt")).write_text("x\ny\n")
        self.runs = [run_data("run-a"), run_data("run-b", 0.5)]
        self.api = patch.object(Tools, "request", side_effect=self.dashboard)
        self.api.start()
        self.addCleanup(self.api.stop)

    def dashboard(self, path):
        if path.startswith("/projects"):
            return self.project
        return [*self.runs, {"id": "foreign", "project_id": "other"}]

    def git(self, *args):
        subprocess.run(["git", *args], check=True, cwd=self.root, capture_output=True)

    def test_live_manifest_code_and_guide_revisions_are_independent(self):
        model = self.root / "src/model.py"
        model.parent.mkdir()
        model.write_text("width = 12\n")
        self.git("init")
        self.git("add", "src")
        self.git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-m", "demo")
        app = context.build(self.tools)
        self.assertEqual(app.facts["unavailable"], [])
        self.assertEqual(app.facts["current_manifests"]["val"]["count"], 2)
        self.assertEqual(app.manual, "demo reference")
        self.assertEqual(app.facts["experiments"]["registered"], 2)
        self.assertNotIn("foreign", app.prompt([]))
        self.assertEqual(app.versions, context.build(self.tools).versions)
        model.write_text("width = 24\n")
        changed = context.build(self.tools)
        self.assertNotEqual(app.versions["code"], changed.versions["code"])
        self.assertEqual(changed.facts["source"]["local_changes"], 1)
        (model.parent / "extra.py").write_text("enabled = True")
        self.assertNotEqual(changed.versions["code"], context.build(self.tools).versions["code"])
        (self.splits / "val.txt").write_text("z\ny\n")
        self.manual.write_text("updated reference")
        fresh = context.build(self.tools)
        self.assertNotEqual(app.versions["dataset"], fresh.versions["dataset"])
        self.assertNotEqual(app.versions["guide"], fresh.versions["guide"])
        self.assertEqual(fresh.manual, "updated reference")

    def test_partial_log_best_epoch_and_unknown_stop_do_not_depend_on_budget(self):
        log = self.root / "output/history.jsonl"
        log.parent.mkdir()
        log.write_text('{"epoch":2,"is_best":true}\n{"epoch":4,"early_stopped":true,"no_improve_count":2}\n{"ep')
        self.runs[0]["metrics_log"] = str(log)
        self.runs[0]["config"]["history_import"] = {"task_id": "run-a", "config_source": "matched_model_template"}
        self.runs[1]["config"]["history_import"] = self.runs[0]["config"]["history_import"]
        result = context.build(self.tools).facts["experiments"]
        self.assertEqual(result["stop_flags"], {"early_stopped": 1, "unknown": 1})
        self.assertEqual(result["imported_same_classes"], 1)
        self.assertEqual(result["recent_same_classes"][0]["best_loss_epoch"], 2)
        self.assertEqual(self.tools.inspect_run("run-a")["curve"]["no_improve_count"], 2)
        self.assertEqual(experiments.curve(self.root, {"metrics_log": str(self.manual)}), {})

    def test_grouping_requires_matching_model_parameters_thresholds_and_class_order(self):
        report = self.tools.compare_experiments()
        self.assertEqual(report["evaluated"], 2)
        self.assertEqual(report["groups"][0]["mean_mAP"], 0.4)
        self.assertAlmostEqual(report["groups"][0]["sample_sd"], 0.141421, places=6)
        task = self.runs[1]
        task["config"]["model"]["width"] = 24
        self.assertEqual(self.tools.compare_experiments()["group_count"], 2)
        task["config"]["model"]["width"] = 12
        task["eval_metrics"]["val"]["metrics"]["operating_score_threshold"] = 0.4
        self.assertEqual(self.tools.compare_experiments()["protocol_count"], 2)
        task["config"]["class_names"].reverse()
        self.assertEqual(self.tools.compare_experiments()["selected"], 1)
        self.assertEqual(self.tools.list_experiments(current_classes=True)["total"], 1)
        self.assertEqual(self.tools.list_experiments(limit=1)["next_offset"], 1)
        with self.assertRaises(ValueError):
            self.tools.compare_experiments(["foreign"])

    def test_untracked_protocol_is_not_inferred_from_current_dataset(self):
        del self.runs[0]["config"]["split_hashes"]
        del self.runs[0]["eval_metrics"]["val"]["metrics"]["metrics_version"]
        del self.runs[0]["eval_metrics"]["val"]["input_key"]
        snap = context.build(self.tools)
        report = snap.facts["experiments"]["validation"]
        self.assertEqual(report["historical"], 1)
        self.assertEqual(report["missing"], ["eval_hash", "metrics_version", "train_hash"])
        self.assertIn("仅描述", report["scope"])
        self.assertEqual(report["group_count"], 2)
        self.assertNotIn(snap.facts["current_manifests"]["val"]["sha256"], str(report))
        protocols = list(report["protocols"].values())
        self.assertIsNone(protocols[0]["val_matches_current"])
        self.assertIs(protocols[1]["val_matches_current"], False)

    def test_skills_and_guide_are_allowlisted(self):
        self.assertEqual(len(context.SKILLS), 6)
        for name in context.SKILLS:
            self.assertIn(f"name: {name}", self.tools.call("read_skill", {"name": name})["workflow"])
        with self.assertRaises(ValueError):
            self.tools.read_skill("../../private")
        with self.assertRaises(ValueError):
            context.guide(self.state, "../demo")
        other = self.state / "projects/other"
        other.symlink_to(self.manual.parent, target_is_directory=True)
        self.assertFalse(context.guide(self.state, "other"))

    def test_structured_memories_validate_quotes_and_ids_then_follow_versions(self):
        snapshot = context.build(self.tools)
        snapshot.versions["code"] = "demo-version"
        items = [
            memory.Item(kind="decision", summary="调整分辨率", quote="调整分辨率", task_ids=[]),
            memory.Item(kind="decision", summary="错把建议当决定", quote="建议继续测试", task_ids=[]),
            memory.Item(kind="finding", summary="测量值有改善", quote="分数有改善", task_ids=["run-b"]),
            memory.Item(kind="finding", summary="伪造其他任务", quote="分数有改善", task_ids=["foreign"]),
            memory.Item(kind="finding", summary="没在对话中引用", quote="分数有改善", task_ids=["run-a"]),
            memory.Item(kind="finding", summary="缺少证据编号", quote="分数有改善", task_ids=[]),
            memory.Item(kind="hypothesis", summary="关于模型的假设", quote="也许容量不足", task_ids=[]),
            memory.Item(kind="hypothesis", summary="password=unsafe", quote="也许容量不足", task_ids=[]),
        ]
        for _ in range(2):
            memory.save(self.history, "demo", snapshot, 10, "调整分辨率",
                        "run-b 分数有改善，建议继续测试，也许容量不足", items)
        self.history.session("demo", new=True)
        self.assertEqual(memory.recall(self.history, "other", snapshot, "", ""), [])
        recalled = memory.recall(self.history, "demo", snapshot, "", "run-b")
        self.assertEqual(len(recalled), 3)
        self.assertEqual(recalled[0]["kind"], "finding")
        self.assertFalse(recalled[0]["review"])
        snapshot.versions["dataset"] = "different"
        del snapshot.evidence["run-b"]
        recalled = memory.recall(self.history, "demo", snapshot, "", "run-b")
        self.assertEqual(len(recalled[0]["review"]), 2)
        with TestClient(create_app(self.root, self.state, 1)) as client:
            data = client.get("/laoyang/demo/knowledge").json()
            self.assertEqual(len(data["memories"]), 3)
            self.assertEqual(data["guide"], "demo reference")
            item = data["memories"][0]["id"]
            path = f"/laoyang/demo/forget/{item}"
            self.assertEqual(client.post(path).status_code, 403)
            client.headers.update({"X-Laoyang": "1"})
            self.assertEqual(client.post(path.replace("demo", "other")).status_code, 404)
            self.assertEqual(client.post(path).status_code, 200)
            self.assertEqual(len(client.get("/laoyang/demo/knowledge").json()["memories"]), 2)

    def test_each_resumed_turn_gets_new_data_and_extraction_failure_is_nonfatal(self):
        self.agent.key = "test"
        harness = MagicMock()
        session = harness.start_session.return_value
        harness.resume_session.return_value = session
        session.run.return_value.finish_reason = "completed"
        session.run.return_value.final_response = "已核对"
        sid, _ = self.history.session("demo")
        with (patch("src.laoyang.agent.DeepSeekHarness") as factory, patch.object(memory, "enabled", return_value=True),
              patch.object(memory, "extract", side_effect=ValueError("invalid"))):
            factory.return_value.__enter__.return_value = harness
            for saved, manual in ((False, "first guide"), (True, "new guide")):
                self.manual.write_text(manual)
                job = {"cancel": False}
                self.agent.active["demo"] = job
                self.agent._turn("demo", sid, saved, job, "查看数据", "")
                self.assertIn(manual, session.run.call_args.args[0])
                worker = self.agent.learning.get("demo")
                if worker:
                    worker.join(4)
                self.assertEqual(self.history.recent(sid)[-1]["role"], "assistant")
            harness.resume_session.assert_called_once_with(sid)
            self.assertIn("demo", self.agent.learning_errors)

    def test_offline_missing_sources_do_not_invent_data(self):
        with patch.object(Tools, "request", side_effect=httpx.ConnectError("unavailable")):
            snap = context.build(self.tools)
        self.assertEqual(snap.manual, "demo reference")
        self.assertIn("项目配置", snap.facts["unavailable"])
        self.assertIn("实验记录", snap.facts["unavailable"])
        self.assertFalse(snap.evidence)
