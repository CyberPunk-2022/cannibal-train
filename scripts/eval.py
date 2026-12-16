"""
评估入口：在指定 split（默认 test）上评估 checkpoint，输出 mAP/AP50/AP75 等指标与可选可视化。
用法：python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth [--split test] [--save-viz dir] [--max-viz 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

import common
ROOT = common.setup_path()

from src.evaluation import evaluate_checkpoint, format_metrics_table, save_visualization
from src.utils import get_logger, init_logging, merge_config

logger = get_logger(__name__)


def main() -> None:
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/models/retinanet.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (e.g. output/retinanet/best.pth)")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--ap-score-threshold", "--score-threshold", dest="score_threshold", type=float, default=None,
        help="Low confidence floor for AP curves (default: eval.ap_score_threshold or 0.001)"
    )
    parser.add_argument(
        "--operating-score-threshold", type=float, default=None,
        help="Independent confidence threshold for Precision/Recall (default 0.25)"
    )
    parser.add_argument(
        "--operating-iou-threshold", type=float, default=None,
        help="IoU threshold for fixed-threshold Precision/Recall (default 0.50)"
    )
    parser.add_argument("--report", type=Path, help="Write metrics and NWD parameters to JSON")
    parser.add_argument("--save-viz", type=str, default=None, help="Save visualization images to this dir")
    parser.add_argument("--max-viz", type=int, default=20, help="Max number of images to visualize when --save-viz")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    data_config_path = model_cfg.get("data_config", "configs/data/default.yaml")
    data_path = ROOT / data_config_path
    with open(data_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    cfg = merge_config(model_cfg, data_cfg)

    return_preds = bool(args.save_viz and args.max_viz > 0)
    result = evaluate_checkpoint(
        cfg,
        args.checkpoint,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        score_threshold=args.score_threshold,
        operating_score_threshold=args.operating_score_threshold,
        operating_iou_threshold=args.operating_iou_threshold,
        return_predictions=return_preds,
    )
    if return_preds:
        metrics, preds, gts, image_paths = result
    else:
        metrics = result

    logger.info(
        "Split=%s  mAP=%.4f  AP50=%.4f  AP75=%.4f  "
        "P@conf=%.3f,IoU=%.2f: %.4f  R: %.4f",
        args.split,
        metrics["mAP"],
        metrics["AP50"],
        metrics["AP75"],
        metrics["operating_score_threshold"],
        metrics["operating_iou_threshold"],
        metrics["precision"],
        metrics["recall"],
    )
    print(format_metrics_table(metrics))
    if args.report:
        model = cfg["model"]
        report = {
            "split": args.split,
            "nwd_weight": model.get("nwd_weight"),
            "nwd_constant": model.get("nwd_constant"),
            "metrics": metrics,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_viz and args.max_viz > 0 and return_preds:
        out_dir = Path(args.save_viz)
        out_dir.mkdir(parents=True, exist_ok=True)
        class_names = list(cfg["class_names"])
        n = min(len(preds), args.max_viz)
        saved = 0
        failed = 0
        for idx in range(n):
            path = image_paths[idx] if idx < len(image_paths) else ""
            out_path = out_dir / f"viz_{idx:04d}.png"
            pred = preds[idx]
            threshold = metrics["operating_score_threshold"]
            keep = pred["scores"] >= threshold
            display_pred = {
                "boxes": pred["boxes"][keep],
                "scores": pred["scores"][keep],
                "labels": pred["labels"][keep],
            }
            try:
                save_visualization(
                    path, display_pred, gts[idx], out_path, class_names,
                    in_normalized=True,
                )
                saved += 1
            except Exception as exc:
                failed += 1
                logger.warning(
                    "Visualization failed for item %d (source=%r): %s",
                    idx, path, exc,
                )
        logger.info(
            "Visualization summary: requested=%d, saved=%d, failed=%d, output=%s",
            n, saved, failed, out_dir.resolve(),
        )
        if saved == 0:
            raise RuntimeError(
                f"No visualization images saved to {out_dir.resolve()}; "
                "inspect warnings above for missing LabelMe image paths/data."
            )


if __name__ == "__main__":
    main()
