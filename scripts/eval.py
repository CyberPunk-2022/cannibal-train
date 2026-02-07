"""
评估入口：在指定 split（默认 test）上评估 checkpoint，输出 mAP/AP50/AP75 等指标与可选可视化。
用法：python scripts/eval.py --config configs/models/retinanet.yaml --checkpoint output/retinanet/best.pth [--split test] [--save-viz dir] [--max-viz 20]
"""
from __future__ import annotations

import argparse
import sys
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
    parser.add_argument("--score-threshold", type=float, default=0.05)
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
        return_predictions=return_preds,
    )
    if return_preds:
        metrics, preds, gts, image_paths = result
    else:
        metrics = result

    logger.info(
        "Split=%s  mAP=%.4f  AP50=%.4f  AP75=%.4f  P=%.4f  R=%.4f",
        args.split,
        metrics["mAP"],
        metrics["AP50"],
        metrics["AP75"],
        metrics["precision"],
        metrics["recall"],
    )
    print(format_metrics_table(metrics))

    if args.save_viz and args.max_viz > 0 and return_preds:
        out_dir = Path(args.save_viz)
        out_dir.mkdir(parents=True, exist_ok=True)
        class_names = list(cfg.get("class_names", ["棉秆"]))
        n = min(len(preds), args.max_viz)
        for idx in range(n):
            path = image_paths[idx]
            if not path or not Path(path).exists():
                continue
            out_path = out_dir / f"viz_{idx:04d}_{Path(path).name}"
            save_visualization(path, preds[idx], gts[idx], out_path, class_names, in_normalized=True)
        logger.info("Saved %d visualization images to %s", n, out_dir)


if __name__ == "__main__":
    main()
