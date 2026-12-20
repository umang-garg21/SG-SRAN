#!/usr/bin/env python3
"""Five-seed Boundary precision/recall/F1 at 2, 3, 5 and 10 deg (Extended Data Table 2).

Same definition as the main tables (metric_panel_hardened.summarize_method): HR and SR
boundary masks from 4-neighbour symmetry-aware misorientation above the threshold, TP/FP/FN
pooled over all test patches of one run. Learned methods: mean and s.d. over seeds 42-46,
from the saved test predictions. Classical interpolants are deterministic and taken from
the single-run sweeps.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import metric_panel_hardened as mph  # noqa: E402

THR = (2.0, 3.0, 5.0, 10.0)
SEEDS = (42, 43, 44, 45, 46)
OUT = ROOT / "analysis/out/reviewer_boundary_pr_five_seed"
IN = "experiments/IN718"
TI = "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train"
RUNS = {
    "IN718": ("Oh", f"{IN}/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/sr_quaternions", {
        "SG-SRAN": f"{IN}/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s{{s}}",
        **{m: f"{IN}/seed_runs/{k}_4x4_s{{s}}" for m, k in [("Atindama", "atindama"), ("Q-RBSA", "qrbsa"), ("QEDSR", "qedsr"),
                                                            ("EDSR", "edsr"), ("RCAN", "rcan"), ("SAN", "san"), ("HAN", "han")]}}),
    "Ti64": ("D6h", f"{TI}/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best/sr_quaternions", {
        "SG-SRAN": f"{TI}/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s{{s}}",
        **{m: f"{TI}/baseline_seed_runs/{k}_s{{s}}" for m, k in [("Atindama", "atindama"), ("Q-RBSA", "qrbsa"), ("QEDSR", "qedsr"),
                                                                ("EDSR", "edsr"), ("RCAN", "rcan"), ("SAN", "san"), ("HAN", "han")]}}),
}


def sr_dir(run: Path) -> Path:
    cands = [d for d in (run / "inference").glob("*/sr_quaternions") if d.parent.name in ("test", "test_best")]
    assert len(cands) == 1, (run, cands)
    return cands[0]


def job(args):
    mat, method, seed, run = args
    sym, ref, _ = RUNS[mat]
    ops = mph.conjugated_ops(mph.configure_symmetry(sym))
    ref, d = ROOT / ref, sr_dir(ROOT / run)
    n = len(list(ref.glob("sample_*_hr.npy")))
    tot = {t: [0, 0, 0] for t in THR}
    for i in range(n):
        hr = mph.load_quat(ref / f"sample_{i:06d}_hr.npy")
        own_hr = d / f"sample_{i:06d}_hr.npy"
        if own_hr.exists():  # same test patch order as the reference
            assert np.abs(np.abs((mph.load_quat(own_hr) * hr).sum(-1)) - 1).max() < 1e-3, (run, i)
        sr = mph.load_quat(d / f"sample_{i:06d}_sr.npy")
        for t in THR:
            hb, pb = mph.boundary_mask_fast(hr, ops, t), mph.boundary_mask_fast(sr, ops, t)
            tot[t][0] += int((pb & hb).sum()); tot[t][1] += int((pb & ~hb).sum()); tot[t][2] += int((~pb & hb).sum())
    res = {}
    for t, (tp, fp, fn) in tot.items():
        res[t] = {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}
    return mat, method, seed, res


def main() -> None:
    jobs = [(mat, m, s, pat.format(s=s)) for mat, (_, _, runs) in RUNS.items() for m, pat in runs.items() for s in SEEDS]
    with Pool(20) as pool:
        out = pool.map(job, jobs)
    rows = []
    for mat, method, seed, res in out:
        for t, v in res.items():
            rows.append({"material": mat, "method": method, "seed": seed, "threshold_deg": t, **v})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_seed.json").write_text(json.dumps(rows, indent=2))
    import pandas as pd
    df = pd.DataFrame(rows)
    agg = df.groupby(["material", "method", "threshold_deg"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    agg.to_csv(OUT / "five_seed_summary.csv")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
