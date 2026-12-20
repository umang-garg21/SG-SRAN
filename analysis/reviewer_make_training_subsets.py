#!/usr/bin/env python3
"""Nested random training-set subsets for the training-size sweep (Reviewer 1, comment 6).

For each dataset, draws a random permutation of training patch ids (seed 42) and keeps
the first 1%, 2%, 5%, 10%, 25% and 50%, so each subset is contained in the next larger one. Each subset
is a new dataset root of symlinks: Train holds only the selected HR/LR pairs; Val and
Test point to the full original splits, so evaluation is unchanged. dataset_info.json
is copied with every path rewritten to the new root and the selected ids recorded.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

SRC = Path("/data/home/umang/Materials/Materials_data_mount/datasets")
DST = Path("/data/home/umang/Materials/Materials_data_mount/datasets_reviewer_trainsize")
DATASETS = ["IN718_QSR_x4", "Ti64_DIC_Mclean_QSR_x4"]
FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]
SEED = 42


def key(name: str) -> str:
    """'<ds>_train_hr_<axis>_block_<id>.npy' -> '<axis>_block_<id>'."""
    m = re.search(r"_(?:hr|lr)_(.+)\.npy$", name)
    return m.group(1)


def main() -> None:
    for ds in DATASETS:
        src = SRC / ds
        hr = sorted((src / "Train/HR_Data").glob("*.npy"))
        lr = {key(p.name): p for p in (src / "Train/LR_Data").glob("*.npy")}
        keys = [key(p.name) for p in hr]
        assert set(keys) == set(lr), ds
        hr_by = {key(p.name): p for p in hr}
        order = np.random.default_rng(SEED).permutation(len(keys))
        for frac in FRACTIONS:
            n = int(round(frac * len(keys)))
            chosen = sorted(keys[i] for i in order[:n])
            root = DST / f"{ds}_train{int(frac * 100)}pct_s{SEED}"
            for sub in ("HR_Data", "LR_Data"):
                (root / "Train" / sub).mkdir(parents=True, exist_ok=True)
            for k in chosen:
                for sub, src_file in (("HR_Data", hr_by[k]), ("LR_Data", lr[k])):
                    link = root / "Train" / sub / src_file.name
                    if not link.exists():
                        os.symlink(src_file, link)
            for split in ("Val", "Test"):
                link = root / split
                if not link.exists():
                    os.symlink(src / split, link)
            info = json.loads((src / "dataset_info.json").read_text())
            # The stored globs may point at another machine's paths; set them explicitly.
            for split in ("Train", "Val", "Test"):
                for kind, sub in (("ORG_glob", "Original_Data"), ("HR_glob", "HR_Data"), ("LR_glob", "LR_Data")):
                    info["splits"][split][kind] = str(root / split / sub / "*.npy")
            info["counts"]["Train"] = {"hr": n, "lr": n, "org": 0}
            info["reviewer_training_subset"] = {
                "source_root": str(src), "fraction": frac, "seed": SEED, "n_train": n,
                "n_train_full": len(keys), "nested": True, "train_keys": chosen,
            }
            (root / "dataset_info.json").write_text(json.dumps(info, indent=2))
            print(ds, frac, n, "->", root)


if __name__ == "__main__":
    main()
