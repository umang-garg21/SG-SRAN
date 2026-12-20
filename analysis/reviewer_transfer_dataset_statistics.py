#!/usr/bin/env python3
"""Microstructural statistics of source and transfer test maps (reviewers R1-02b, R2-M04).

For each dataset's evaluation patches (HR grids), using symmetry-aware nearest-neighbour
disorientation (proper rotations of O or D6) between 4-connected HR pixels:
  * boundary fraction: neighbour pairs with disorientation > 5 deg (the evaluation threshold)
  * mean linear-intercept length in HR pixels = 1 / boundary fraction (per line step)
  * low-angle fraction: pairs with 0.5 deg < disorientation <= 5 deg (intragranular gradients
    and indexing noise)
  * near-60 deg fraction of boundary pairs (FCC: consistent with Sigma-3 twins; angle only)
  * LR-cell boundary content: fraction of 4x4 HR blocks containing a > 5 deg boundary pair
These describe the orientation maps used as SR inputs/targets; they do not measure
diffraction-pattern properties.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

D = Path("/data/home/umang/Materials/Materials_data_mount/datasets")
SETS = {
    "IN718 (FCC, source test)": (D / "IN718_QSR_x4/Test/HR_Data", "O"),
    "CoNi (FCC, transfer target)": (D / "Scan1_x250_QSR_x4/Train/HR_Data", "O"),
    "Ti-6Al-4V (HCP, source test)": (D / "Ti64_DIC_Mclean_QSR_x4/Test/HR_Data", "D6"),
    "Ti-Al (HCP, transfer target)": (D / "Ti_Al_1pct_QSR_x4/Test/HR_Data", "D6"),
}
OUT = ROOT / "analysis/out/reviewer_transfer_dataset_statistics"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (folder, sym) in SETS.items():
        ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(sym)))
        files = sorted(glob.glob(str(folder / "*.npy")))
        angs, block_flags, shapes, nonfinite = [], [], set(), []
        for f in files:
            q = np.load(f).astype(np.float64)
            n = np.linalg.norm(q, axis=-1, keepdims=True)
            bad = ~np.isfinite(q).all(-1) | (n[..., 0] < 1e-6)
            nonfinite.append(bad.mean())
            q = np.where(bad[..., None], np.array([1.0, 0, 0, 0]), q / np.where(n < 1e-6, 1, n))
            shapes.add(q.shape[:2])
            h, w = q.shape[:2]
            ah = symmetry_misorientation_degrees(q[:, :-1].reshape(-1, 4), q[:, 1:].reshape(-1, 4), ops).reshape(h, w - 1)
            av = symmetry_misorientation_degrees(q[:-1].reshape(-1, 4), q[1:].reshape(-1, 4), ops).reshape(h - 1, w)
            ah[bad[:, :-1] | bad[:, 1:]] = np.nan
            av[bad[:-1] | bad[1:]] = np.nan
            cat = np.concatenate([ah.ravel(), av.ravel()])
            angs.append(cat[np.isfinite(cat)])
            bmask = np.zeros((h, w), bool)
            bmask[:, :-1] |= ah > 5
            bmask[:-1, :] |= av > 5
            hb, wb = h // 4, w // 4
            block_flags.append(bmask[: hb * 4, : wb * 4].reshape(hb, 4, wb, 4).any(axis=(1, 3)).ravel())
        a = np.concatenate(angs)
        b = a > 5.0
        res[name] = {
            "n_patches": len(files),
            "hr_shapes": sorted(list(shapes)),
            "nonfinite_pixel_fraction": float(np.mean(nonfinite)),
            "boundary_pair_fraction_gt5deg": float(b.mean()),
            "mean_intercept_length_hr_px": float(1.0 / b.mean()),
            "low_angle_pair_fraction_0p5_to_5deg": float(((a > 0.5) & (a <= 5)).mean()),
            "near_60deg_fraction_of_boundary_pairs": float(((a[b] >= 58.0) & (a[b] <= 62.0)).mean()),
            "lr_cells_containing_boundary_fraction": float(np.concatenate(block_flags).mean()),
        }
        print(name, json.dumps(res[name]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
