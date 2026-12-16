"""Offline checks for the RT-DETR templates, using synthetic targets."""

from pathlib import Path
import unittest

import torch
from torch.nn import functional as F
import yaml

from src.models import build_model
from src.models.modules.dysample_bifpn import DySampleV2, BiFPNFuseV2
from src.models.modules.nwd import nwd_regression_loss


class FusionTests(unittest.TestCase):
    def test_zero_offsets_match_bilinear_upsampling(self):
        layer = DySampleV2(2, 1, 256)
        x = torch.randn(2, 256, 3, 9)
        with torch.no_grad():
            layer.offset.weight.zero_()
            layer.offset.bias.zero_()
        expected = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(layer(x), expected, atol=3e-6, rtol=1e-5)

    def test_fusion_gradient_and_shape(self):
        fusion = BiFPNFuseV2(n=2, channels=256)
        x = torch.randn(1, 256, 3, 20, requires_grad=True)
        up = DySampleV2(2, 1, 256)(x)
        result = fusion(torch.cat((up, torch.randn_like(up)), dim=1))
        self.assertEqual(result.shape, (1, 512, 6, 40))
        result.square().mean().backward()
        for param in (x, fusion.w, fusion.mix_logit):
            self.assertTrue(torch.isfinite(param.grad).all())
        with self.assertRaises(ValueError):
            fusion(x)

    def test_nwd_matching_and_empty_boxes(self):
        for n in (0, 2):
            box = torch.rand(n, 4, requires_grad=True)
            loss = nwd_regression_loss(box, box.detach(), (96, 320))
            self.assertEqual(loss.item(), 0.0)
            loss.backward()
            self.assertTrue(torch.isfinite(box.grad).all())

    def test_templates_with_synthetic_data(self):
        files = sorted(
            (Path(__file__).resolve().parents[1] / "configs/models").glob("rtdetr_*.yaml")
        )
        self.assertTrue(files)
        for path in files:
            with self.subTest(config=path.name):
                self.check_model(path)

    def check_model(self, path):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["model"].update(pretrained_backbone=False, image_size=[96, 320])
        model = build_model(cfg, num_classes=3)
        images = torch.rand(2, 3, 96, 320)
        model.eval()
        with torch.no_grad():
            predictions = model(images)
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0]["boxes"].shape[1], 4)
        targets = [
            {"boxes": torch.tensor([[30.0, 10.0, 80.0, 50.0]]), "labels": torch.tensor([3])},
            {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)},
        ]
        model.train()
        loss = model(images, targets)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        if cfg["model"]["name"].startswith("rtdetr_dsconv"):
            self.assertGreater(model._model.criterion.nwd_nonempty_calls, 0)
