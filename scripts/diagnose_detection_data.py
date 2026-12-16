"""Count labels and check the configured split without constructing a detector."""

import argparse
from collections import Counter

import yaml

import common

ROOT = common.setup_path()

from src.data import build_dataset
from src.utils import merge_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 scans the entire split")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("data_config"):
        with (ROOT / cfg["data_config"]).open(encoding="utf-8") as f:
            cfg = merge_config(cfg, yaml.safe_load(f))
    names = cfg.get("class_names")
    if not names or len(set(names)) != len(names):
        parser.error("class_names must be non-empty and unique")

    size = tuple(cfg.get("model", {}).get("image_size", (640, 640)))
    dataset = build_dataset(cfg, args.split, is_train=False, image_size=size)
    count = min(len(dataset), args.limit or len(dataset))
    counts = Counter()
    empty = 0
    for i in range(count):
        labels = dataset[i]["labels"].tolist()
        if any(label < 0 or label >= len(names) for label in labels):
            raise ValueError(f"Out-of-range label in sample {i}")
        counts.update(labels)
        empty += int(not labels)
    print(f"{args.split}: {count} images, {empty} without matching boxes")
    for i, name in enumerate(names):
        print(f"{i} {name}: {counts[i]}")


if __name__ == "__main__":
    main()
