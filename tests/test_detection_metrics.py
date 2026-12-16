import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src.data import load_labelme
from src.evaluation import compute_detection_metrics, save_visualization


def sample(boxes, scores=None, labels=None):
    result = {
        "boxes": torch.tensor(boxes).reshape(-1, 4),
        "labels": torch.tensor(labels if labels is not None else [0] * len(boxes)),
    }
    if scores is not None:
        result["scores"] = torch.tensor(scores)
    return result


A, B = [0.0, 0.0, 0.3, 0.4], [0.6, 0.6, 1.0, 1.0]


class DetectionMetricsTests(unittest.TestCase):
    def test_image_identity_and_ap_endpoints(self):
        gt = [sample([A]), sample([B])]
        preds = [sample([A], [0.8]), sample([B], [0.9])]
        good = compute_detection_metrics(preds, gt, 1)
        self.assertEqual(good["mAP"], 1.0)
        self.assertEqual(len(good["iou_thresholds"]), 10)
        wrong = compute_detection_metrics(preds[::-1], gt, 1)
        self.assertEqual((wrong["mAP"], wrong["tp"], wrong["fp"], wrong["fn"]), (0, 0, 2, 2))

    def test_duplicate_detections_and_absent_classes(self):
        pred = sample([A, A, B], [0.9, 0.8, 0.95], [0, 0, 1])
        m = compute_detection_metrics([pred], [sample([A])], 2)
        self.assertEqual(m["mAP"], 1)
        self.assertEqual(m["precision"], 1 / 3)
        self.assertEqual(m["per_class"][0]["fp"], 1)
        self.assertEqual(m["per_class"][1]["fp"], 1)
        self.assertIsNone(m["per_class"][1]["AP0.5"])

    def test_operating_threshold_does_not_change_ap(self):
        pred = [sample([A, B], [0.9, 0.3])]
        gt = [sample([A, B])]
        high = compute_detection_metrics(pred, gt, 1, operating_score_threshold=0.5)
        low = compute_detection_metrics(pred, gt, 1, operating_score_threshold=0.2)
        self.assertEqual(high["mAP"], low["mAP"])
        self.assertEqual((high["recall"], low["recall"]), (0.5, 1.0))
        self.assertEqual(high["per_class"][0]["fn"], 1)

    def test_no_predictions_and_invalid_inputs(self):
        m = compute_detection_metrics([sample([], [])], [sample([A])], 1)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["mAP"]), (0, 0, 1, 0))
        with self.assertRaises(ValueError):
            compute_detection_metrics([], [sample([A])], 1)
        with self.assertRaises(ValueError):
            compute_detection_metrics(
                [], [], 1, ap_score_threshold=0.6, operating_score_threshold=0.4
            )
        with self.assertRaises(ValueError):
            compute_detection_metrics([sample([A], [0.8], [1])], [sample([A])], 1)

    def test_embedded_image_renders_without_system_fonts(self):
        with TemporaryDirectory() as root:
            img = io.BytesIO()
            Image.new("RGB", (96, 32)).save(img, format="PNG")
            path = Path(root) / "标注.json"
            path.write_text(
                json.dumps(
                    {
                        "imageWidth": 96,
                        "imageHeight": 32,
                        "shapes": [],
                        "imageData": base64.b64encode(img.getvalue()).decode(),
                    }
                ),
                encoding="utf-8",
            )
            annotation = load_labelme(path, Path(root), ["物体"])
            dest = Path(root) / "结果.png"
            with patch("src.evaluation.visualize._get_label_font", return_value=None):
                save_visualization(
                    annotation["image_path"], sample([A], [0.9]), sample([B]), dest, ["物体"]
                )
            with Image.open(dest) as result:
                self.assertEqual(result.size, (96, 32))
                self.assertIsNotNone(result.getbbox())
