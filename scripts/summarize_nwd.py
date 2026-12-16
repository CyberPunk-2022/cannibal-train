"""Collect validation and test metrics from NWD parameter sweeps into a CSV."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports", type=Path, nargs="+", help="JSON reports produced by eval.py --report"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        tp, fp, fn = (metrics[key] for key in ("tp", "fp", "fn"))
        denom = 2 * tp + fp + fn
        row = {
            "report": path.stem,
            "split": report["split"],
            "weight": report.get("nwd_weight"),
            "constant": report.get("nwd_constant"),
            "F1": 2 * tp / denom if denom else 0,
        }
        for key in (
            "ap_score_threshold",
            "operating_score_threshold",
            "operating_iou_threshold",
            "mAP",
            "AP50",
            "AP75",
            "precision",
            "recall",
            "tp",
            "fp",
            "fn",
        ):
            row[key] = metrics[key]
        rows.append(row)
    rows.sort(key=lambda row: (row["split"] != "val", -row["mAP"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
