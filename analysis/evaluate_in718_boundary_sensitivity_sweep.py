#!/usr/bin/env python3
"""IN718 4x4 boundary-threshold and boundary-band sensitivity sweep."""

from __future__ import annotations

import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis"))

import metric_panel_hardened as mph  # noqa: E402


OUT_DIR = ROOT / "analysis/out/in718_boundary_sensitivity_sweep_20260723"
THRESHOLDS_DEG = [2.0, 5.0, 10.0, 15.0]
BAND_RADII_PX = [1, 3, 5, 7]
CLASSICAL = ("Nearest", "Bicubic", "SLERP", "Symm-SLERP")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# IN718 Boundary Sensitivity Sweep",
        "",
        "Boundary masks are recomputed at 2, 5, 10 and 15 degrees. Boundary-band "
        "misorientation is recomputed for band radii 1, 3, 5 and 7 pixels around "
        "the HR boundary mask. The sweep uses existing IN718 4x4 prediction "
        "summaries and is not integrated into the manuscript tables.",
        "",
    ]
    fields = [
        "threshold_deg",
        "band_radius_px",
        "method",
        "boundary_f1",
        "boundary_f1_tol1",
        "boundary_band_mean_deg",
        "interior_mean_deg",
        "gt_boundary_fraction",
        "gt_band_fraction",
    ]
    records = []
    for row in rows:
        rec = {}
        for key in fields:
            value = row[key]
            if isinstance(value, float):
                value = round(value, 6)
            rec[key] = value
        records.append(rec)
    widths = {key: max(len(key), *(len(str(rec[key])) for rec in records)) for key in fields}
    lines.append("| " + " | ".join(key.ljust(widths[key]) for key in fields) + " |")
    lines.append("| " + " | ".join("-" * widths[key] for key in fields) + " |")
    for rec in records:
        lines.append("| " + " | ".join(str(rec[key]).ljust(widths[key]) for key in fields) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    dataset = mph.DATASETS["IN718_indist"]
    ref_dir = ROOT / dataset["ref"]
    ids = mph.sample_ids(ref_dir)
    sym_quats = mph.configure_symmetry(dataset["symmetry"])
    ops = mph.conjugated_ops(sym_quats)

    methods: OrderedDict[str, Path | None] = OrderedDict((name, None) for name in CLASSICAL)
    methods["SG-SRAN"] = ref_dir
    for name, method_dir in dataset["methods"].items():
        methods[name] = ROOT / method_dir

    records = []
    for sid in ids:
        lr = mph.load_quat(mph.lr_path(ref_dir, sid))
        hr = mph.load_quat(mph.hr_path(ref_dir, sid))
        out_hw = tuple(hr.shape[:2])
        hr_boundaries = {
            threshold: mph.boundary_mask_fast(hr, ops, threshold_deg=threshold)
            for threshold in THRESHOLDS_DEG
        }
        records.append(
            {
                "sample_id": sid,
                "lr": lr,
                "hr": hr,
                "out_hw": out_hw,
                "hr_boundaries": hr_boundaries,
            }
        )

    rows: list[dict[str, Any]] = []
    for method, method_dir in methods.items():
        print(method, flush=True)
        buckets: dict[tuple[float, int], dict[str, Any]] = {
            (threshold, radius): {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "gt": 0,
                "sr": 0,
                "pixels": 0,
                "band_pixels": 0,
                "boundary_band": [],
                "interior": [],
                "tol_f1": [],
            }
            for threshold in THRESHOLDS_DEG
            for radius in BAND_RADII_PX
        }
        invalid_samples: list[int] = []
        invalid_entries = 0
        for rec in records:
            sid = int(rec["sample_id"])
            try:
                sr = mph.method_field(method, method_dir, rec["lr"], rec["out_hw"], sid)
            except mph.NonFiniteQuaternionError as exc:
                invalid_samples.append(sid)
                invalid_entries += int(exc.n_bad)
                continue
            hr = rec["hr"]
            mis = mph.misorientation_fast(sr, hr, ops)
            for threshold in THRESHOLDS_DEG:
                gt_boundary = rec["hr_boundaries"][threshold]
                sr_boundary = mph.boundary_mask_fast(sr, ops, threshold_deg=threshold)
                _, _, tol_f1 = mph.tolerant_boundary_f1(sr_boundary, gt_boundary, radius=1)
                tp = int(np.logical_and(sr_boundary, gt_boundary).sum())
                fp = int(np.logical_and(sr_boundary, np.logical_not(gt_boundary)).sum())
                fn = int(np.logical_and(np.logical_not(sr_boundary), gt_boundary).sum())
                for radius in BAND_RADII_PX:
                    band = mph.dilate_no_wrap(gt_boundary, radius=radius, square=False)
                    bucket = buckets[(threshold, radius)]
                    bucket["tp"] += tp
                    bucket["fp"] += fp
                    bucket["fn"] += fn
                    bucket["gt"] += int(gt_boundary.sum())
                    bucket["sr"] += int(sr_boundary.sum())
                    bucket["pixels"] += int(gt_boundary.size)
                    bucket["band_pixels"] += int(band.sum())
                    bucket["boundary_band"].append(mis[band].reshape(-1))
                    bucket["interior"].append(mis[np.logical_not(band)].reshape(-1))
                    bucket["tol_f1"].append(tol_f1)

        for (threshold, radius), bucket in buckets.items():
            tp = bucket["tp"]
            fp = bucket["fp"]
            fn = bucket["fn"]
            f1 = 2.0 * tp / (2.0 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            rows.append(
                {
                    "dataset": "IN718",
                    "task": "4x4",
                    "method": method,
                    "n_samples": len(records),
                    "n_valid_samples": len(records) - len(invalid_samples),
                    "n_invalid_samples": len(invalid_samples),
                    "invalid_entries": invalid_entries,
                    "invalid_sample_ids": ",".join(f"{sid:06d}" for sid in invalid_samples),
                    "threshold_deg": threshold,
                    "band_radius_px": radius,
                    "gt_boundary_fraction": bucket["gt"] / bucket["pixels"],
                    "sr_boundary_fraction": bucket["sr"] / bucket["pixels"],
                    "gt_band_fraction": bucket["band_pixels"] / bucket["pixels"],
                    "boundary_f1": f1,
                    "boundary_f1_tol1": float(np.mean(bucket["tol_f1"])),
                    "boundary_band_mean_deg": float(np.mean(np.concatenate(bucket["boundary_band"])))
                    if bucket["boundary_band"]
                    else float("nan"),
                    "interior_mean_deg": float(np.mean(np.concatenate(bucket["interior"])))
                    if bucket["interior"]
                    else float("nan"),
                }
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "boundary_sensitivity_sweep.csv", rows)
    (OUT_DIR / "boundary_sensitivity_sweep.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "dataset": "IN718",
                    "task": "4x4",
                    "thresholds_deg": THRESHOLDS_DEG,
                    "band_radii_px": BAND_RADII_PX,
                    "source_ref_dir": str(ref_dir),
                    "note": (
                        "Post-hoc sensitivity sweep from existing predictions; not integrated. "
                        "Methods with non-finite quaternion files are evaluated on the remaining samples, "
                        "matching the hardened metric-panel policy for non-OCRP baselines."
                    ),
                },
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_markdown(OUT_DIR / "boundary_sensitivity_sweep.md", rows)
    print(f"Wrote {OUT_DIR / 'boundary_sensitivity_sweep.csv'}")
    print(f"Wrote {OUT_DIR / 'boundary_sensitivity_sweep.md'}")


if __name__ == "__main__":
    main()
