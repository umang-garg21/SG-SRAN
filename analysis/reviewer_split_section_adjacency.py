#!/usr/bin/env python3
"""Quantify spatial proximity between test and training patches (reviewer R1-01a).

Both in-domain datasets are built from consecutive 2D sections of 3D EBSD volumes
(Original_Data files named <axis>_block_<section index>). Splits were assigned per
section. For each test patch this script reports the gap (in sections) to the
nearest training section cut along the same axis, the in-plane overlap of the test
crop with crops from training sections at +-1, and, for adjacent sections, the
fraction of pixels whose fundamental-zone quaternions agree within 2 degrees (a lower
bound on orientation agreement because no symmetry search is applied).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "analysis/out/reviewer_phase2_crop_reconstruction/crop_origins.csv"
DATA = Path("/data/home/umang/Materials/Materials_data_mount/datasets")
ROOTS = {"IN718": DATA / "IN718_QSR_x4", "Ti-6Al-4V": DATA / "Ti64_DIC_Mclean_QSR_x4"}
OUT = ROOT / "analysis/out/reviewer_split_section_adjacency"


def overlap(a, b) -> float:
    oy = max(0, min(a.crop_y0_in_original_map + a.crop_height, b.crop_y0_in_original_map + b.crop_height)
             - max(a.crop_y0_in_original_map, b.crop_y0_in_original_map))
    ox = max(0, min(a.crop_x0_in_original_map + a.crop_width, b.crop_x0_in_original_map + b.crop_width)
             - max(a.crop_x0_in_original_map, b.crop_x0_in_original_map))
    return oy * ox / float(a.crop_height * a.crop_width)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(CROPS)
    d["axis"] = d.hr_file.str.extract(r"_hr_([xyz])_block")[0]
    d["section"] = d.hr_file.str.extract(r"_block_(\d+)")[0].astype(int)
    summary = {}
    rows = []
    for ds, g in d.groupby("dataset"):
        extents = {ax: (int(s.section.min()), int(s.section.max()), len(s)) for ax, s in g.groupby("axis")}
        tr = g[g.split == "Train"]
        agree = []
        for _, r in g[g.split == "Test"].iterrows():
            same = tr[tr.axis == r.axis]
            gap = int(np.abs(same.section - r.section).min())
            nb = same[np.abs(same.section - r.section) <= 1]
            ov = max([overlap(r, s) for _, s in nb.iterrows()], default=0.0)
            rows.append({"dataset": ds, "hr_file": r.hr_file, "axis": r.axis, "section": int(r.section),
                         "nearest_train_section_gap": gap, "max_overlap_with_adjacent_train_crop": ov})
            if len(agree) < 30 and len(nb):
                s = nb.iloc[0]
                a = np.load(ROOTS[ds] / "Test/Original_Data" / r.original_file).reshape(-1, 4).astype(np.float64)
                b = np.load(ROOTS[ds] / "Train/Original_Data" / s.original_file).reshape(-1, 4).astype(np.float64)
                if a.shape == b.shape:
                    ang = np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(1)), 0, 1)))
                    agree.append(float((ang < 2.0).mean()))
        sub = pd.DataFrame([x for x in rows if x["dataset"] == ds])
        summary[ds] = {
            "section_index_ranges_by_axis": extents,
            "n_test": int(len(sub)),
            "frac_test_with_train_section_at_gap_1": float((sub.nearest_train_section_gap == 1).mean()),
            "frac_test_with_train_section_within_gap_2": float((sub.nearest_train_section_gap <= 2).mean()),
            "adjacent_train_crop_overlap_mean": float(sub.max_overlap_with_adjacent_train_crop.mean()),
            "adjacent_train_crop_overlap_median": float(sub.max_overlap_with_adjacent_train_crop.median()),
            "frac_test_overlap_ge_half": float((sub.max_overlap_with_adjacent_train_crop >= 0.5).mean()),
            "adjacent_full_section_pixels_within_2deg_lower_bound_mean": float(np.mean(agree)) if agree else None,
            "adjacent_full_section_pairs_checked": len(agree),
        }
    pd.DataFrame(rows).to_csv(OUT / "test_patch_adjacency.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
