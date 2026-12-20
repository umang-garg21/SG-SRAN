#!/usr/bin/env python3
"""Clustering-threshold sweep (2, 3, 5 deg) on IN718 and Ti-6Al-4V with the same 5x5 window.

Both materials use the 5x5 support/cluster window. Within each material only the clustering
threshold (cluster_threshold_deg and the matching cluster_feature_l2_threshold) changes;
all other settings are those of the base run, seed 42.
  IN718 base: ..._l4_s42_w5window_20260717_2256 (5x5 window, 2 deg; supplies the 2 deg point)
  Ti64 base : ..._l6_w5local_s42 (published, 5x5 window, 5 deg; supplies the 5 deg point)
New runs: IN718 3 and 5 deg; Ti64 2 and 3 deg, under experiments/reviewer_cluster_threshold/.

  python analysis/reviewer_cluster_threshold_sweep.py make
  python analysis/reviewer_cluster_threshold_sweep.py score <material> <threshold>
Scoring uses the same test inputs, corruptions and metrics as reviewer_input_noise_robustness.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_EXP = ROOT / "experiments/reviewer_cluster_threshold"
OUT = ROOT / "analysis/out/reviewer_cluster_threshold_sweep"
BASE = {
    "IN718": (ROOT / "experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_w5window_20260717_2256", 2.0, "fcc_in718", "Oh"),
    "Ti64": (ROOT / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42", 5.0, "hcp_ti6al4v", "D6h"),
}
CONDITIONS = [("clean", 0.0), ("scatter", 1.0), ("scatter", 2.0), ("misindex", 0.05), ("misindex", 0.10)]


def run_dir(mat: str, thr: float, seed: int = 42) -> Path:
    base, base_thr, _, _ = BASE[mat]
    if seed == 42 and thr == base_thr:
        return base
    return OUT_EXP / mat / f"sgsran_w5_cluster{thr:g}deg_s{seed}"


def make() -> None:
    for mat, (base, base_thr, _, _) in BASE.items():
        cfg = json.loads((base / "config_new.json").read_text())
        assert cfg["window_size"] == 5 and cfg.get("cluster_window_size") == 5, mat
        for thr in (2.0, 3.0, 5.0):
            if thr == base_thr:
                continue
            new = run_dir(mat, thr)
            (new / "logs").mkdir(parents=True, exist_ok=True)
            text = json.dumps(cfg).replace(str(base), str(new))
            c = json.loads(text)
            c["cluster_threshold_deg"] = thr
            c["cluster_feature_l2_threshold"] = float(np.deg2rad(thr))
            c["reviewer_cluster_threshold"] = {"source_run": str(base.relative_to(ROOT)), "changed": {
                "cluster_threshold_deg": thr, "cluster_feature_l2_threshold": float(np.deg2rad(thr))},
                "window_size": 5, "cluster_window_size": 5}
            out = json.dumps(c, indent=2)
            assert str(base) not in out, (mat, thr, "source run path survived")
            assert c["checkpoints_dir"].startswith(str(new)), (mat, thr, c["checkpoints_dir"])
            (new / "config_new.json").write_text(out)
            print(new)


def score(mat: str, thr: float, seed: int = 42, exp_override: str | None = None, out_name: str | None = None) -> None:
    import torch
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
    import metric_panel_hardened as mph
    from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS
    from analysis.reviewer_input_noise_robustness import corrupt
    from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
    from training.config_utils import load_and_prepare_config

    _, _, key, sym = BASE[mat]
    exp = ROOT / exp_override if exp_override else run_dir(mat, thr, seed)
    spec = next(m for m in MATERIALS if m["key"] == key)
    ops = mph.conjugated_ops(mph.configure_symmetry(sym))
    dev = torch.device("cuda")
    cfg = load_and_prepare_config(exp / "config_new.json")
    assert abs(float(cfg["cluster_threshold_deg"]) - thr) < 1e-9
    assert int(cfg["seed"]) == seed, (cfg["seed"], seed)
    model = _load_model_from_checkpoint(cfg, exp / "checkpoints/best_model.pt", device=dev).eval()
    sdir = Path(spec["sample_dir"]); n = len(list(sdir.glob("sample_*_hr.npy")))
    hr_all = [np.load(sdir / f"sample_{i:06d}_hr.npy").astype(np.float32) for i in range(n)]
    lr_all = [np.load(sdir / f"sample_{i:06d}_lr.npy").astype(np.float32) for i in range(n)]
    hb_all = [mph.boundary_mask_fast(h, ops, 5.0) for h in hr_all]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / out_name if out_name else OUT / (f"{mat}_cluster{thr:g}deg.json" if seed == 42 else f"{mat}_cluster{thr:g}deg_s{seed}.json")
    rows = []
    for kind, level in CONDITIONS:
        t0 = time.time(); errs, tp, fp, fn = [], 0, 0, 0
        for i in range(n):
            lr = corrupt(lr_all[i], kind, level, seed=1000 * i + int(level * 1000) + (7 if kind == "misindex" else 0))
            flat = torch.from_numpy(lr).to(dev).reshape(-1, 4)
            with torch.enable_grad():
                sr = model.forward_sr(flat, lr_shape=tuple(lr.shape[:2]), normalize_input=True)
            sr = sr.reshape(lr.shape[0] * 4, lr.shape[1] * 4, 4).detach().cpu().numpy()
            sr = sr / np.linalg.norm(sr, axis=-1, keepdims=True)
            errs.append(float(mph.misorientation_fast(sr, hr_all[i], ops).mean()))
            pb = mph.boundary_mask_fast(sr, ops, 5.0)
            tp += int((pb & hb_all[i]).sum()); fp += int((pb & ~hb_all[i]).sum()); fn += int((~pb & hb_all[i]).sum())
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        row = {"material": mat, "cluster_threshold_deg": thr, "run": str(exp.relative_to(ROOT)), "seed": seed, "corruption": kind,
               "level": level, "n": n, "mean_err_deg": float(np.mean(errs)), "boundary_precision": P,
               "boundary_recall": R, "boundary_f1": 2 * P * R / max(P + R, 1e-12), "seconds": time.time() - t0}
        rows.append(row); path.write_text(json.dumps(rows, indent=2))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    elif sys.argv[1] == "score_exp":  # score_exp <mat> <thr> <seed> <exp_dir> <out_name.json>
        score(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    else:
        score(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 42)
