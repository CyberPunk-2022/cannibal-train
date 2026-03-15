"""
从 LabelMe JSON 的 imageData 字段中反序列化图片，保存为 PNG 到指定目录。
用法：python scripts/extract_images.py [--out data/extracted_images]
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "images"


def extract(json_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {json_dir}")
        return
    saved = 0
    for jf in json_files:
        with open(jf, encoding="utf-8") as f:
            raw = json.load(f)
        image_data = raw.get("imageData")
        if not image_data:
            continue
        try:
            data = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as e:
            print(f"  Skip {jf.name}: {e}")
            continue
        out_path = out_dir / f"{jf.stem}.png"
        img.save(out_path)
        saved += 1
    print(f"Done: {saved}/{len(json_files)} images saved to {out_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default=str(DATA_DIR), help="Directory with LabelMe JSON files")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "extracted_images"), help="Output directory")
    args = parser.parse_args()
    extract(Path(args.src), Path(args.out))
