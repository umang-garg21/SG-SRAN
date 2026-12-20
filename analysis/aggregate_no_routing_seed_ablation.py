#!/usr/bin/env python3
"""Aggregate per-seed no-routing ablation metric JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = [
    "mis_mean_deg",
    "mis_median_deg",
    "p68_deg",
    "p95_deg",
    "p99_deg",
    "boundary_f1",
    "interior_mean_deg",
    "boundary_band_mean_deg",
    "psnr_ipf_xyz_db",
    "ssim_ipf_xyz",
    "spurious_rate",
    "composition_recall",
    "composition_f1",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.input_dir.glob("*.json")):
        if path.name in {"manifest.json", "aggregate_metrics.json"}:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = dict(payload["summary"])
        row["metrics_json"] = str(path)
        stem = path.stem.split("_")
        if len(stem) >= 3:
            row["material_key"] = stem[0]
            row["mode_key"] = stem[1]
            row["seed_key"] = stem[2]
        rows.append(row)

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("material_key", ""), row.get("mode_key", ""))].append(row)

    aggregates = []
    for (material, mode), group in sorted(grouped.items()):
        agg = {
            "row_type": "aggregate",
            "material_key": material,
            "mode_key": mode,
            "n_seeds": len(group),
            "method": group[0].get("method", "") if group else "",
            "task": group[0].get("task", "") if group else "",
        }
        for metric in METRICS:
            values = np.asarray([row.get(metric, np.nan) for row in group], dtype=np.float64)
            agg[f"{metric}_mean"] = float(np.nanmean(values))
            agg[f"{metric}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        aggregates.append(agg)

    payload = {"per_seed": rows, "aggregate": aggregates}
    (args.input_dir / "aggregate_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(args.input_dir / "per_seed_metrics.csv", rows)
    write_csv(args.input_dir / "aggregate_metrics.csv", aggregates)
    write_csv(args.input_dir / "metrics.csv", rows + aggregates)

    for row in aggregates:
        print(
            f"{row['material_key']} {row['mode_key']}: "
            f"mean={row['mis_mean_deg_mean']:.4f}+/-{row['mis_mean_deg_std']:.4f}, "
            f"p95={row['p95_deg_mean']:.4f}+/-{row['p95_deg_std']:.4f}, "
            f"BF1={row['boundary_f1_mean']:.4f}+/-{row['boundary_f1_std']:.4f}, "
            f"CompF1={row['composition_f1_mean']:.4f}+/-{row['composition_f1_std']:.4f}"
        )


if __name__ == "__main__":
    main()
