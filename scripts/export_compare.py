"""
多模型对比：对多组 (config, checkpoint) 在指定 split 上评估，输出对比表（Markdown）。
用法：python scripts/export_compare.py --split test --output report.md config1.yaml ckpt1.pth config2.yaml ckpt2.pth ...
或：  python scripts/export_compare.py --split test --pairs "retinanet.yaml,best.pth" "other.yaml,other_best.pth" --output report.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

import common
ROOT = common.setup_path()

from src.evaluation import evaluate_checkpoint, format_compare_table
from src.utils import get_logger, init_logging, merge_config

logger = get_logger(__name__)


def main() -> None:
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output", type=str, default=None, help="Write comparison table to this file (Markdown)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pairs", type=str, nargs="*", help="Pairs of config,checkpoint (e.g. retinanet.yaml,output/retinanet/best.pth)")
    parser.add_argument("config_checkpoint", type=str, nargs="*", help="Alternating config and checkpoint paths")
    args = parser.parse_args()

    pairs: list[tuple[str, str]] = []
    if args.pairs:
        for s in args.pairs:
            parts = s.split(",", 1)
            if len(parts) != 2:
                logger.warning("Skip invalid pair: %s", s)
                continue
            pairs.append((parts[0].strip(), parts[1].strip()))
    if args.config_checkpoint:
        if len(args.config_checkpoint) % 2 != 0:
            logger.error("config_checkpoint must be alternating config, checkpoint, ...")
            sys.exit(1)
        for i in range(0, len(args.config_checkpoint), 2):
            pairs.append((args.config_checkpoint[i], args.config_checkpoint[i + 1]))

    if not pairs:
        logger.error("No (config, checkpoint) pairs given. Use --pairs or config1 ckpt1 config2 ckpt2 ...")
        sys.exit(1)

    rows = []
    for config_path, ckpt_path in pairs:
        config_path = ROOT / config_path if not Path(config_path).is_absolute() else Path(config_path)
        ckpt_path = ROOT / ckpt_path if not Path(ckpt_path).is_absolute() else Path(ckpt_path)
        if not config_path.exists():
            logger.warning("Config not found: %s", config_path)
            continue
        if not ckpt_path.exists():
            logger.warning("Checkpoint not found: %s", ckpt_path)
            continue
        with open(config_path, encoding="utf-8") as f:
            model_cfg = yaml.safe_load(f)
        data_config_path = model_cfg.get("data_config", "configs/data/default.yaml")
        with open(ROOT / data_config_path, encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        cfg = merge_config(model_cfg, data_cfg)
        name = config_path.stem + "@" + ckpt_path.stem
        logger.info("Evaluating %s ...", name)
        metrics = evaluate_checkpoint(
            cfg,
            ckpt_path,
            split=args.split,
            batch_size=args.batch_size,
        )
        row = {"model": name, **metrics}
        rows.append(row)

    table = format_compare_table(rows, model_key="model")
    print(table)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
        logger.info("Wrote comparison table to %s", out)


if __name__ == "__main__":
    main()
