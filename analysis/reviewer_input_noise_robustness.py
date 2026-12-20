#!/usr/bin/env python3
"""Robustness to orientation-level input errors (Reviewer 2, minor question 3).

Lower dose or shorter dwell degrades EBSD patterns; after indexing, this appears in the
orientation map as (i) larger angular scatter of correctly indexed points and (ii) more
mis-indexed points. We cannot vary dose in our data, so we corrupt the LR inputs of the
held-out test sets with these two error types and measure how each method's output
degrades against the clean HR reference. The trained models are not retrained.

Corruptions (applied to LR orientations only; fixed seeds, identical for every method):
  scatter_a : each LR orientation is rotated by a random rotation vector drawn from an
              isotropic 3D Gaussian whose mean rotation angle is a (0.5, 1, 2 deg)
  misindex_p: a fraction p (2, 5, 10%) of LR points is replaced by uniformly random
              orientations

Metrics over all HR pixels: mean symmetry-aware misorientation to the clean HR map, and
pooled Boundary F1 at 5 deg. Usage: argv[1] = fcc_in718 | hcp_ti6al4v; argv[2] =
comma-separated method subset (optional).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import metric_panel_hardened as mph  # noqa: E402
from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS  # noqa: E402
from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint  # noqa: E402
from inference.infer_jangid_baseline import _load_model as load_baseline  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402
from training.train_jangid_baseline import (  # noqa: E402
    conjugate_scalar_first_chw, forward_baseline_active_from_passive, to_chw, to_hwc_numpy,
)
from utils import reduce_to_fz_min_angle  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402

SYM = {"fcc_in718": "Oh", "hcp_ti6al4v": "D6h"}
BASE = {
    "fcc_in718": ("experiments/IN718/seed_runs", {"RCAN": "rcan_4x4_s42", "HAN": "han_4x4_s42", "SAN": "san_4x4_s42",
                  "EDSR": "edsr_4x4_s42", "QEDSR": "qedsr_4x4_s42", "Q-RBSA": "qrbsa_4x4_s42"}),
    "hcp_ti6al4v": ("experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs", {
                    "RCAN": "rcan_s42", "HAN": "han_s42", "SAN": "san_s42", "EDSR": "edsr_s42",
                    "QEDSR": "qedsr_s42", "Q-RBSA": "qrbsa_s42"}),
}
CONDITIONS = [("clean", 0.0), ("scatter", 0.5), ("scatter", 1.0), ("scatter", 2.0),
              ("misindex", 0.02), ("misindex", 0.05), ("misindex", 0.10)]
OUT = ROOT / "analysis/out/reviewer_input_noise_robustness"


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def corrupt(lr: np.ndarray, kind: str, level: float, seed: int) -> np.ndarray:
    if kind == "clean":
        return lr.copy()
    rng = np.random.default_rng(seed)
    if kind == "scatter":
        sigma = np.deg2rad(level) / (2.0 * np.sqrt(2.0 / np.pi))  # mean |w| of 3D Gaussian = 2*sqrt(2/pi)*sigma
        w = rng.normal(0.0, sigma, size=lr.shape[:-1] + (3,))
        ang = np.linalg.norm(w, axis=-1, keepdims=True)
        axis = w / np.maximum(ang, 1e-12)
        dq = np.concatenate([np.cos(ang / 2), axis * np.sin(ang / 2)], -1)
        out = qmul(lr, dq)
    else:
        out = lr.copy()
        mask = rng.random(lr.shape[:-1]) < level
        rnd = rng.normal(size=(int(mask.sum()), 4))
        out[mask] = rnd / np.linalg.norm(rnd, axis=-1, keepdims=True)
    out = out / np.linalg.norm(out, axis=-1, keepdims=True)
    return out.astype(np.float32)


def main() -> None:
    key = sys.argv[1]
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    spec = next(m for m in MATERIALS if m["key"] == key)
    sym_quats = mph.configure_symmetry(SYM[key])
    ops = mph.conjugated_ops(sym_quats)
    proper = resolve_symmetry(SYM[key]).proper_subgroup
    dev = torch.device("cuda")
    sdir = Path(spec["sample_dir"])
    n = len(list(sdir.glob("sample_*_hr.npy")))
    hr_all = [np.load(sdir / f"sample_{i:06d}_hr.npy").astype(np.float32) for i in range(n)]
    lr_all = [np.load(sdir / f"sample_{i:06d}_lr.npy").astype(np.float32) for i in range(n)]
    hr_bnd = [mph.boundary_mask_fast(h, ops, 5.0) for h in hr_all]

    methods: dict[str, object] = {}
    cfg = load_and_prepare_config(Path(spec["exp_dir"]) / "config_new.json")
    sg = _load_model_from_checkpoint(cfg, Path(spec["exp_dir"]) / "checkpoints/best_model.pt", device=dev).eval()

    def run_sgsran(lr):
        flat = torch.from_numpy(lr).to(dev).reshape(-1, 4)
        with torch.enable_grad():
            sr = sg.forward_sr(flat, lr_shape=tuple(lr.shape[:2]), normalize_input=True)
        return sr.reshape(lr.shape[0] * 4, lr.shape[1] * 4, 4).detach().cpu().numpy()

    methods["SG-SRAN"] = run_sgsran
    root, runs = BASE[key]
    for name, run in runs.items():
        exp = ROOT / root / run
        bcfg = json.loads((exp / "config.json").read_text())
        model = load_baseline(bcfg, exp / "checkpoints/best_model.pt", dev)

        def run_base(lr, model=model):
            with torch.no_grad():
                x = to_chw(torch.from_numpy(lr)[None].to(dev))
                sr = conjugate_scalar_first_chw(forward_baseline_active_from_passive(model, x))
            q = to_hwc_numpy(sr[0]).astype(np.float32)
            return reduce_to_fz_min_angle(q, sym=proper, normalize=True, hemisphere=True, return_op_map=False)

        methods[name] = run_base
    for name in ("Nearest", "Symm-SLERP"):
        methods[name] = (lambda lr, name=name: mph.method_field(name, None, lr, (lr.shape[0] * 4, lr.shape[1] * 4), 0))
    if only:
        methods = {k: v for k, v in methods.items() if k in only}

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{key}{'_' + '_'.join(sorted(only)) if only else ''}.json"
    rows = []
    for name, fn in methods.items():
        for kind, level in CONDITIONS:
            t0 = time.time()
            errs, tp, fp, fn_ = [], 0, 0, 0
            for i in range(n):
                lr = corrupt(lr_all[i], kind, level, seed=1000 * i + int(level * 1000) + (7 if kind == "misindex" else 0))
                sr = np.asarray(fn(lr), dtype=np.float32)
                sr = sr / np.linalg.norm(sr, axis=-1, keepdims=True)
                errs.append(float(mph.misorientation_fast(sr, hr_all[i], ops).mean()))
                pb = mph.boundary_mask_fast(sr, ops, 5.0)
                tp += int((pb & hr_bnd[i]).sum()); fp += int((pb & ~hr_bnd[i]).sum()); fn_ += int((~pb & hr_bnd[i]).sum())
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn_, 1)
            row = {"method": name, "corruption": kind, "level": level, "n": n,
                   "mean_err_deg": float(np.mean(errs)), "boundary_precision": prec, "boundary_recall": rec,
                   "boundary_f1": 2 * prec * rec / max(prec + rec, 1e-12), "seconds": time.time() - t0}
            rows.append(row)
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            out_path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
