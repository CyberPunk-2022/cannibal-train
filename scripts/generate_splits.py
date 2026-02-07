"""
根据数据配置扫描标注 JSON，按比例划分 train/val/test 并持久化到 splits/。
运行前请确保 configs/data/default.yaml 中 data_root、annotations_dir 指向实际数据。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import get_logger, init_logging

logger = get_logger(__name__)


def _resolve_image_path(json_path: Path, data_root: Path, raw: dict) -> Path | None:
    """根据 JSON 内容解析图像路径，若文件存在则返回。"""
    image_path_raw = raw.get("imagePath", "")
    if image_path_raw:
        candidate = (json_path.parent / image_path_raw).resolve()
        if candidate.exists():
            return candidate
        candidate = (data_root / image_path_raw).resolve()
        if candidate.exists():
            return candidate
    stem = json_path.stem
    for ext in (".bmp", ".jpg", ".jpeg", ".png"):
        candidate = json_path.parent / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def generate_splits(
    data_root: str | Path,
    annotations_dir: str,
    splits_dir: str,
    split_ratio: list[float],
    split_seed: int,
) -> None:
    """
    扫描 annotations_dir 下所有 .json，过滤掉图像不存在的样本，
    按 split_ratio 划分并写入 splits_dir/train.txt, val.txt, test.txt。
    每行：相对 data_root 的 json 路径（如 images/xxx.json）。
    """
    data_root = Path(data_root).resolve()
    ann_dir = data_root / annotations_dir
    out_dir = data_root / splits_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if abs(sum(split_ratio) - 1.0) > 1e-6 or len(split_ratio) != 3:
        raise ValueError("split_ratio 必须为 [train, val, test] 且和为 1")

    jsons = list(ann_dir.rglob("*.json"))
    valid: list[Path] = []
    for jp in jsons:
        try:
            with open(jp, encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            continue
        if _resolve_image_path(jp, data_root, raw) is not None:
            valid.append(jp)

    random.seed(split_seed)
    random.shuffle(valid)
    n = len(valid)
    t1 = int(n * split_ratio[0])
    t2 = int(n * (split_ratio[0] + split_ratio[1]))
    train_list = valid[:t1]
    val_list = valid[t1:t2]
    test_list = valid[t2:]

    def rel_path(p: Path) -> str:
        try:
            return p.relative_to(data_root).as_posix()
        except ValueError:
            return str(p)

    for name, paths in (
        ("train", train_list),
        ("val", val_list),
        ("test", test_list),
    ):
        out_file = out_dir / f"{name}.txt"
        with open(out_file, "w", encoding="utf-8") as f:
            for p in paths:
                f.write(rel_path(p) + "\n")
        logger.info("%s: %d samples -> %s", name, len(paths), out_file)

    logger.info("Total valid samples: %d (skipped %d invalid)", n, len(jsons) - n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate train/val/test splits from LabelMe JSONs.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data/default.yaml",
        help="Path to data config YAML",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override data_root in config")
    parser.add_argument("--seed", type=int, default=None, help="Override split_seed in config")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_root = args.data_root or cfg.get("data_root", "data")
    annotations_dir = cfg.get("annotations_dir", "images")
    splits_dir = cfg.get("splits_dir", "splits")
    split_ratio = cfg.get("split_ratio", [0.7, 0.2, 0.1])
    split_seed = args.seed if args.seed is not None else cfg.get("split_seed", 42)

    init_logging()
    logger.info("Data root: %s, annotations_dir: %s", data_root, annotations_dir)
    generate_splits(
        data_root=data_root,
        annotations_dir=annotations_dir,
        splits_dir=splits_dir,
        split_ratio=split_ratio,
        split_seed=split_seed,
    )


if __name__ == "__main__":
    main()
