"""
验证数据层：加载配置 -> 构建 DataLoader -> 取一个 batch 并打印形状。
需先运行 generate_splits.py 生成 data/splits/*.txt，且 data_root 下存在图像与 JSON。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# 将项目根目录加入 path，便于直接运行脚本
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_dataloader
from src.utils import get_logger, init_logging

logger = get_logger(__name__)


def main() -> None:
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/data/default.yaml")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    loader = build_dataloader(
        cfg,
        args.split,
        is_train=(args.split == "train"),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=(640, 640),
        pin_memory=False,
    )
    batch = next(iter(loader))
    logger.info("Batch keys: %s", list(batch.keys()))
    logger.info("images shape: %s", batch["images"].shape)
    for i in range(len(batch["num_boxes"])):
        logger.info(
            "  sample %d: num_boxes=%s, boxes=%s, labels=%s",
            i,
            batch["num_boxes"][i],
            batch["boxes"][i].shape,
            batch["labels"][i].shape,
        )
    logger.info("Data pipeline OK.")


if __name__ == "__main__":
    main()
