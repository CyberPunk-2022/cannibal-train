import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from src.dashboard.api import tasks
from src.dashboard.app import create_app
from src.dashboard.core.db import DEFAULT_PROJECT_ID
from src.dashboard.core.run_artifacts import split_directory
from src.training.checkpoint import save_checkpoint


class DashboardArtifactsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model_cfg = self.root / "configs/models/retinanet.yaml"
        model_cfg.parent.mkdir(parents=True)
        model_cfg.write_text("model: {name: retinanet}\ntrain: {num_workers: 0}\n")
        self.client = TestClient(create_app(self.root))
        self.store = tasks._store
        self.project = f"/api/projects/{DEFAULT_PROJECT_ID}"
        self.client.patch(self.project, json={"class_names": ["sample"]}).raise_for_status()
        images = self.root / "data/images"
        images.mkdir(parents=True)
        for index in range(100):
            Image.new("RGB", (8, 8)).save(images / f"{index}.png")
            (images / f"{index}.json").write_text(json.dumps({"imagePath": f"{index}.png"}))
        self.split(42)
        self.task = self.create()
        self.url = "/api/tasks/" + self.task["id"]
        self.best = Path(self.task["output_dir"]) / "best.pth"
        save_checkpoint(self.best, torch.nn.Linear(1, 1), 4,
                        extra={"val_loss": 0.2, "best_val_loss": 0.2})
        self.store.update_task(self.task["id"], status="completed")

    def split(self, seed):
        self.client.post(self.project + "/split", json={
            "split_seed": seed, "split_ratio": [0.7, 0.15, 0.15],
        }).raise_for_status()

    def create(self):
        response = self.client.post("/api/tasks", json={"project_id": DEFAULT_PROJECT_ID, "name": "demo"})
        response.raise_for_status()
        return response.json()

    def samples(self, config, split="test"):
        path = split_directory(self.root, config) / f"{split}.txt"
        return set(path.read_text().splitlines())

    def test_resplit_preserves_original_and_legacy_tasks(self):
        config = self.task["config"]
        legacy = {**config, "splits_dir": "splits"}
        del legacy["split_hashes"]
        old = self.store.create_task(
            project_id=DEFAULT_PROJECT_ID, name="legacy", config=legacy,
            output_dir=str(self.root / "legacy"), model_config_path="",
        )
        original = self.samples(config)
        self.assertEqual(len(original), 15)
        self.split(43)
        new = self.create()
        self.assertNotEqual(self.samples(new["config"]), original)
        for task in [self.task, old]:
            saved = self.store.get_task(task["id"])["config"]
            self.assertEqual(self.samples(saved), original)
            self.assertFalse(self.samples(saved) & self.samples(config, "train"))

    @patch("src.dashboard.api.tasks.evaluate_checkpoint", return_value={"metrics_version": 2})
    def test_evaluation_cache_checks_inputs_across_both_endpoints(self, evaluate):
        url = self.url + "/eval"
        self.assertFalse(self.client.get(url).json()["cached"])
        self.assertTrue(self.client.post(url + "/start").json()["cached"])
        self.split(43)
        self.assertTrue(self.client.get(url).json()["cached"])
        self.assertFalse(self.client.get(url + "?refresh=1").json()["cached"])
        self.assertEqual(self.samples(evaluate.call_args.args[0]), self.samples(self.task["config"]))
        self.best.write_bytes(b"changed")
        self.assertFalse(self.client.get(self.url).json()["eval_metrics"])
        self.assertFalse(self.client.get(url).json()["cached"])
        self.assertEqual(evaluate.call_count, 3)
        (self.best.parent / "splits/test.txt").write_text("changed")
        self.assertEqual(self.client.post(url + "/start").status_code, 409)
        self.assertEqual(self.client.get(url).status_code, 409)

    def test_resume_survives_parent_deletion_and_unimproved_epochs(self):
        response = self.client.post(self.url + "/resume", json={"extra_epochs": 2})
        response.raise_for_status()
        child = response.json()
        self.assertEqual(child["current_epoch"], 5)
        self.assertEqual(child["total_epochs"], 7)
        self.assertEqual(self.samples(child["config"]), self.samples(self.task["config"]))
        self.client.delete(self.url).raise_for_status()
        out = Path(child["output_dir"])
        self.assertTrue((out / "splits/test.txt").exists())
        self.assertTrue(Path(child["resume_from"]).exists())
        cfg = {**child["config"], "output": {"dir": str(out), "exp_name": "."}}
        run_file = out / "run_config.yaml"
        run_file.write_text(yaml.safe_dump(cfg))
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]):
            import train

        def train_batch(model, loader, optimizer, *args, **kwargs):
            optimizer.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            return {"loss": 0.5}

        argv = ["train.py", "--config", str(run_file), "--resume", child["resume_from"]]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train, "init_logging"),
            patch.object(train, "build_dataloader", return_value=[]),
            patch.object(train, "build_model", return_value=torch.nn.Linear(1, 1)),
            patch.object(train, "run_train_epoch", side_effect=train_batch),
            patch.object(train, "run_val_epoch", side_effect=[0.3, 0.4]),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            train.main()
        self.store.update_task(child["id"], status="completed")
        with patch.object(tasks, "evaluate_checkpoint", return_value={"metrics_version": 2}) as evaluate:
            self.client.get(f"/api/tasks/{child['id']}/eval").raise_for_status()
            selected = Path(evaluate.call_args.args[1])
        self.assertEqual(selected, out / "best.pth")
        self.assertEqual(torch.load(selected, weights_only=True)["val_loss"], 0.2)
        self.assertEqual(torch.load(out / "last.pth", weights_only=True)["val_loss"], 0.4)

    def test_broken_checkpoint_does_not_create_a_bogus_resume(self):
        self.best.write_bytes(b"broken")
        self.assertEqual(self.client.post(self.url + "/resume").status_code, 400)
        self.assertEqual(len(self.store.list_tasks()), 1)
