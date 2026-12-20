#!/usr/bin/env python3
"""U3-7: ED Table 7 training-set size, SG-SRAN IN718 rows, unified C1.

Adapted from analysis/reviewer_trainsize_score.py (whose run list is a local variable and
cannot be patched): identical test arrays, forward pass, post-processing and metrics
(mean per-patch symmetry-aware misorientation; pooled Boundary F1 at 5 deg). Helpers are
imported from the original modules. Runs:
  100 % = C1 s42 (experiments/reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s42)
  50, 25, 2, 1 % and 10, 5 % (equal optimiser steps) = experiments/reviewer_unified_C1/IN718/train*_s42
RCAN rows are NOT recomputed: copied from analysis/out/reviewer_trainsize_score/fcc_in718.json.
Unfinished runs are skipped (re-run the step later; finished rows are cached in the output).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

import numpy as np  # noqa: E402

PUBLISHED = rc.ROOT / "analysis/out/reviewer_trainsize_score/fcc_in718.json"
RUNS = [
    ("SG-SRAN", 100, rc.c1_run(42)),
    ("SG-SRAN", 50, rc.UNIFIED / "train50pct_s42"),
    ("SG-SRAN", 25, rc.UNIFIED / "train25pct_s42"),
    ("SG-SRAN eqsteps", 10, rc.UNIFIED / "train10pct_eqsteps_s42"),
    ("SG-SRAN eqsteps", 5, rc.UNIFIED / "train5pct_eqsteps_s42"),
    ("SG-SRAN", 2, rc.UNIFIED / "train2pct_s42"),
    ("SG-SRAN", 1, rc.UNIFIED / "train1pct_s42"),
]


def main() -> None:
    rc.require(rc.c1_sr_dir(42), *(r / "config_new.json" for _, _, r in RUNS), PUBLISHED,
               finished_runs=(rc.c1_run(42),))
    import torch
    import metric_panel_hardened as mph
    from analysis.reviewer_input_noise_robustness import SYM
    from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
    from training.config_utils import load_and_prepare_config

    key = "fcc_in718"
    ops = mph.conjugated_ops(mph.configure_symmetry(SYM[key]))
    dev = torch.device("cuda")
    sdir = rc.c1_sr_dir(42)
    n = len(list(sdir.glob("sample_*_hr.npy")))
    hr_all = [np.load(sdir / f"sample_{i:06d}_hr.npy").astype(np.float32) for i in range(n)]
    lr_all = [np.load(sdir / f"sample_{i:06d}_lr.npy").astype(np.float32) for i in range(n)]
    hr_bnd = [mph.boundary_mask_fast(h, ops, 5.0) for h in hr_all]

    out = rc.step_dir("u3_7_ed_table7_trainsize")
    out_path = out / "fcc_in718_C1.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["method"], r["train_pct"]) for r in rows}
    for method, pct, exp in RUNS:
        if (method, pct) in done:
            continue
        if not rc.finished(exp):
            print(key, method, pct, "not finished; skipped", flush=True)
            continue
        cfg = load_and_prepare_config(exp / "config_new.json")
        assert cfg["window_size"] == 5 and float(cfg["cluster_threshold_deg"]) == 5.0 and not cfg["use_hr_conv2"], exp
        model = _load_model_from_checkpoint(cfg, exp / "checkpoints/best_model.pt", device=dev).eval()
        errs, tp, fp, fn_ = [], 0, 0, 0
        for i in range(n):
            lr = lr_all[i]
            flat = torch.from_numpy(lr).to(dev).reshape(-1, 4)
            with torch.enable_grad():
                sr = model.forward_sr(flat, lr_shape=tuple(lr.shape[:2]), normalize_input=True)
            sr = sr.reshape(lr.shape[0] * 4, lr.shape[1] * 4, 4).detach().cpu().numpy().astype(np.float32)
            sr = sr / np.linalg.norm(sr, axis=-1, keepdims=True)
            errs.append(float(mph.misorientation_fast(sr, hr_all[i], ops).mean()))
            pb = mph.boundary_mask_fast(sr, ops, 5.0)
            tp += int((pb & hr_bnd[i]).sum()); fp += int((pb & ~hr_bnd[i]).sum()); fn_ += int((~pb & hr_bnd[i]).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn_, 1)
        row = {"method": method, "train_pct": pct, "run": str(exp.relative_to(rc.ROOT)), "n": n,
               "epochs": int(cfg["epochs"]), "mean_err_deg": float(np.mean(errs)), "boundary_precision": prec,
               "boundary_recall": rec, "boundary_f1": 2 * prec * rec / max(prec + rec, 1e-12), "model": "C1 unified"}
        rows.append(row)
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        out_path.write_text(json.dumps(rows, indent=2))
        del model
        torch.cuda.empty_cache()
    pub = json.loads(PUBLISHED.read_text())
    table = sorted(rows, key=lambda r: -r["train_pct"]) + \
        [dict(r, model="published (unchanged)") for r in pub if r["method"].startswith("RCAN")] + \
        [dict(r, model="submitted SG-SRAN 9x9/2deg (reference only)") for r in pub if r["method"].startswith("SG-SRAN")]
    rc.write_json(out / "ed_table7_rows.json", table)
    for r in table:
        print(f"{r['model'][:28]:28s} {r['method']:16s} {r['train_pct']:4d}%  mean={r['mean_err_deg']:.3f}  BF1={r['boundary_f1']:.3f}")


if __name__ == "__main__":
    main()
