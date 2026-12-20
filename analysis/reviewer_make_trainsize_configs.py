#!/usr/bin/env python3
"""Configs for the training-size sweep (Reviewer 1, comment 6).

Copies the seed-42 configs of the published SG-SRAN and RCAN runs, points them at the
nested 5%/10%/25%/50% training subsets, and scales epochs (and warm-up) by 1/fraction so every
run takes the same number of optimizer steps as the full-data run. Every absolute path
that referred to the source run is rewritten to the new experiment directory; the
script refuses to write a config that still mentions a source experiment directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = Path("/data/home/umang/Materials/Materials_data_mount/datasets_reviewer_trainsize")
DS = Path("/data/home/umang/Materials/Materials_data_mount/datasets")
OUT = ROOT / "experiments/reviewer_trainsize"

RUNS = [  # (material, model, source exp dir, config name, dataset)
    ("IN718", "sgsran", "experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42", "config_new.json", "IN718_QSR_x4"),
    ("IN718", "rcan", "experiments/IN718/seed_runs/rcan_4x4_s42", "config.json", "IN718_QSR_x4"),
    ("Ti64", "sgsran", "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42", "config_new.json", "Ti64_DIC_Mclean_QSR_x4"),
    ("Ti64", "rcan", "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42", "config.json", "Ti64_DIC_Mclean_QSR_x4"),
]


def rewrite(obj, src_dir: str, new_dir: str, old_root: str, new_root: str):
    if isinstance(obj, dict):
        return {k: rewrite(v, src_dir, new_dir, old_root, new_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite(v, src_dir, new_dir, old_root, new_root) for v in obj]
    if isinstance(obj, str):
        return obj.replace(src_dir, new_dir).replace(old_root, new_root)
    return obj


def main() -> None:
    # argv: fractions in percent (default 25 50); argv "--models" not used. Existing configs are not overwritten.
    fracs = [int(a) for a in sys.argv[1:]] or [25, 50]
    for mat, model, src, cfg_name, ds in RUNS:
        cfg = json.loads((ROOT / src / cfg_name).read_text())
        for frac in fracs:
            new = OUT / mat / f"{model}_train{frac}pct_s42"
            if (new / cfg_name).exists():
                print("exists, skipped:", new)
                continue
            new.mkdir(parents=True, exist_ok=True)
            c = rewrite(cfg, str(ROOT / src), str(new), str(DS / ds), str(SUB / f"{ds}_train{frac}pct_s42"))
            scale = 100 // frac
            c["epochs"] = int(cfg["epochs"]) * scale
            # Validate at the same spacing in optimizer steps as the full-data run.
            c["val_freq"] = int(cfg.get("val_freq", 1)) * scale
            for holder in (c, c.get("scheduler", {}) if isinstance(c.get("scheduler"), dict) else {}):
                if "warmup_epochs" in holder:
                    holder["warmup_epochs"] = int(holder["warmup_epochs"]) * scale
            c["reviewer_trainsize"] = {"source_run": src, "train_fraction": frac / 100,
                                       "epochs_scaled_by": scale, "rule": "equal optimizer steps"}
            text = json.dumps(c, indent=2)
            # Safety: nothing may still point at the source run or the full training set.
            assert str(ROOT / src) not in text, (mat, model, "source run path survived")
            assert f'"{DS / ds}"' not in text, (mat, model, "full dataset root survived")
            (new / cfg_name).write_text(text)
            print(new, c["epochs"], "epochs")


if __name__ == "__main__":
    main()
