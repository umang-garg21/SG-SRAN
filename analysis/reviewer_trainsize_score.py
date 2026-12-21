#!/usr/bin/env python3
"""Score the training-set-size runs (Reviewer 1, comment 6) on the held-out test sets.

For each material, scores SG-SRAN, RCAN and QEDSR trained on 1-100% of the training
split (100% = the published seed-42 runs, which the reduced runs were cloned from). The
test inputs, metrics and post-processing are identical to the clean condition of
reviewer_input_noise_robustness.py: mean symmetry-aware misorientation per patch, averaged
over patches, and pooled Boundary F1 at 5 deg. Runs whose training has not finished are
skipped. Usage: argv[1] = fcc_in718 | hcp_ti6al4v.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import metric_panel_hardened as mph  # noqa: E402
from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS  # noqa: E402
from analysis.reviewer_input_noise_robustness import BASE, SYM  # noqa: E402
from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint  # noqa: E402
from inference.infer_jangid_baseline import _load_model as load_baseline  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402
from training.train_jangid_baseline import (  # noqa: E402
    conjugate_scalar_first_chw, forward_baseline_active_from_passive, to_chw, to_hwc_numpy,
)
from utils import reduce_to_fz_min_angle  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402

MAT_DIR = {"fcc_in718": "IN718", "hcp_ti6al4v": "Ti64"}
OUT = ROOT / "analysis/out/reviewer_trainsize_score"


def finished(exp: Path) -> bool:
    for name in ("train.out", "train_resume.out"):
        out = exp / name
        if out.exists() and "Best val loss" in out.read_bytes()[-4000:].decode(errors="ignore"):
            return True
    return False


def main() -> None:
    key = sys.argv[1]
    spec = next(m for m in MATERIALS if m["key"] == key)
    ops = mph.conjugated_ops(mph.configure_symmetry(SYM[key]))
    proper = resolve_symmetry(SYM[key]).proper_subgroup
    dev = torch.device("cuda")
    sdir = Path(spec["sample_dir"])
    n = len(list(sdir.glob("sample_*_hr.npy")))
    hr_all = [np.load(sdir / f"sample_{i:06d}_hr.npy").astype(np.float32) for i in range(n)]
    lr_all = [np.load(sdir / f"sample_{i:06d}_lr.npy").astype(np.float32) for i in range(n)]
    hr_bnd = [mph.boundary_mask_fast(h, ops, 5.0) for h in hr_all]

    rt = ROOT / "experiments/reviewer_trainsize" / MAT_DIR[key]
    base_root, base_runs = BASE[key]
    runs = [
        ("SG-SRAN", 100, Path(spec["exp_dir"])),
        ("SG-SRAN", 50, rt / "sgsran_train50pct_s42"),
        ("SG-SRAN", 25, rt / "sgsran_train25pct_s42"),
        ("SG-SRAN", 10, rt / "sgsran_train10pct_s42"),
        ("SG-SRAN", 5, rt / "sgsran_train5pct_s42"),
        ("SG-SRAN", 2, rt / "sgsran_train2pct_s42"),
        ("SG-SRAN", 1, rt / "sgsran_train1pct_s42"),
        ("SG-SRAN seed43", 5, rt / "sgsran_train5pct_s43"),
        ("SG-SRAN eqsteps", 5, rt / "sgsran_train5pct_eqsteps_s42"),
        ("SG-SRAN eqsteps", 10, rt / "sgsran_train10pct_eqsteps_s42"),
        ("RCAN eqsteps", 10, rt / "rcan_train10pct_eqsteps_s42"),
        ("RCAN eqsteps", 5, rt / "rcan_train5pct_eqsteps_s42"),
        ("RCAN", 100, ROOT / base_root / base_runs["RCAN"]),
        ("RCAN", 50, rt / "rcan_train50pct_s42"),
        ("RCAN", 25, rt / "rcan_train25pct_s42"),
        ("RCAN", 10, rt / "rcan_train10pct_s42"),
        ("RCAN", 2, rt / "rcan_train2pct_s42"),
        ("RCAN", 1, rt / "rcan_train1pct_s42"),
        # QEDSR: all subset runs use equal optimizer steps (drop_last-aware).
        ("QEDSR", 100, ROOT / base_root / base_runs["QEDSR"]),
    ] + [("QEDSR", p, rt / f"qedsr_train{p}pct_s42") for p in (50, 25, 10, 5, 2, 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{key}.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {(r["method"], r["train_pct"]) for r in rows}
    for method, pct, exp in runs:
        if (method, pct) in done:
            continue
        if pct < 100 and not finished(exp):
            print(key, method, pct, "not finished; skipped", flush=True)
            continue
        if method.startswith("SG-SRAN"):
            cfg = load_and_prepare_config(exp / "config_new.json")
            model = _load_model_from_checkpoint(cfg, exp / "checkpoints/best_model.pt", device=dev).eval()

            def fn(lr, model=model):
                flat = torch.from_numpy(lr).to(dev).reshape(-1, 4)
                with torch.enable_grad():
                    sr = model.forward_sr(flat, lr_shape=tuple(lr.shape[:2]), normalize_input=True)
                return sr.reshape(lr.shape[0] * 4, lr.shape[1] * 4, 4).detach().cpu().numpy()
        else:
            model = load_baseline(json.loads((exp / "config.json").read_text()), exp / "checkpoints/best_model.pt", dev)

            def fn(lr, model=model):
                with torch.no_grad():
                    x = to_chw(torch.from_numpy(lr)[None].to(dev))
                    sr = conjugate_scalar_first_chw(forward_baseline_active_from_passive(model, x))
                q = to_hwc_numpy(sr[0]).astype(np.float32)
                return reduce_to_fz_min_angle(q, sym=proper, normalize=True, hemisphere=True, return_op_map=False)

        errs, tp, fp, fn_ = [], 0, 0, 0
        for i in range(n):
            sr = np.asarray(fn(lr_all[i]), dtype=np.float32)
            sr = sr / np.linalg.norm(sr, axis=-1, keepdims=True)
            errs.append(float(mph.misorientation_fast(sr, hr_all[i], ops).mean()))
            pb = mph.boundary_mask_fast(sr, ops, 5.0)
            tp += int((pb & hr_bnd[i]).sum()); fp += int((pb & ~hr_bnd[i]).sum()); fn_ += int((~pb & hr_bnd[i]).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn_, 1)
        row = {"method": method, "train_pct": pct, "run": str(exp.relative_to(ROOT)), "n": n,
               "mean_err_deg": float(np.mean(errs)), "boundary_precision": prec, "boundary_recall": rec,
               "boundary_f1": 2 * prec * rec / max(prec + rec, 1e-12)}
        rows.append(row)
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        out_path.write_text(json.dumps(rows, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
