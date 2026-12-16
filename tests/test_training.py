import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.training import load_checkpoint, run_val_epoch, save_checkpoint


class TrainingTests(unittest.TestCase):
    def test_best_loss_roundtrip_and_legacy_fallback(self):
        model = nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "last.pth"
            for extra in ({"val_loss": 0.6, "best_val_loss": 0.3}, {"val_loss": 0.7}):
                save_checkpoint(path, model, 5, extra=extra)
                metadata = {}
                self.assertEqual(load_checkpoint(path, model, metadata=metadata), 5)
                self.assertEqual(metadata, extra)

    def test_validation_does_not_train_batch_norm(self):
        class LossModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm2d(3)

            def forward(self, images, targets):
                if not self.training:
                    raise AssertionError("Detection loss requires training mode")
                return {"loss": self.norm(images).mean()}

        model = LossModel()
        batch = {
            "images": torch.ones(1, 3, 16, 16),
            "boxes": [torch.empty(0, 4)],
            "labels": [torch.empty(0, dtype=torch.long)],
        }
        run_val_epoch(model, [batch], torch.device("cpu"), image_size=(16, 16), num_classes=1)
        self.assertEqual(model.norm.num_batches_tracked.item(), 0)
