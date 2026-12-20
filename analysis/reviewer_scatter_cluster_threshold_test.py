#!/usr/bin/env python3
"""Why is SG-SRAN on IN718 sensitive to LR orientation scatter but not to misindexing?

Hypothesis: the IN718 model clusters LR features with a 2 deg threshold (Ti-6Al-4V: 5 deg).
With 2 deg mean scatter, neighbouring samples of one grain differ by more than 2 deg, so a grain
is split into many clusters and spurious boundaries appear inside grains. Test: re-run the
corrupted IN718 inputs with the clustering threshold raised to 5 deg at inference (no retraining).
Usage: argv[1] = cluster threshold in deg; argv[2] = corruption; argv[3] = level.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import metric_panel_hardened as mph  # noqa: E402
from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS  # noqa: E402
from analysis.reviewer_input_noise_robustness import corrupt  # noqa: E402
from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402

thr, kind, level = float(sys.argv[1]), sys.argv[2], float(sys.argv[3])
spec = next(m for m in MATERIALS if m["key"] == "fcc_in718")
ops = mph.conjugated_ops(mph.configure_symmetry("Oh"))
cfg = load_and_prepare_config(Path(spec["exp_dir"]) / "config_new.json")

# cfg is a ConfigNamespace, not a dict: set the attributes the model loader reads.
cfg["cluster_threshold_deg"] = thr
cfg["cluster_feature_l2_threshold"] = float(np.deg2rad(thr))
dev = torch.device("cuda")
model = _load_model_from_checkpoint(cfg, Path(spec["exp_dir"]) / "checkpoints/best_model.pt", device=dev).eval()
core_thr = [m.cluster_feature_l2_threshold for m in model.modules() if hasattr(m, "cluster_feature_l2_threshold")]
assert core_thr and all(abs(t - np.deg2rad(thr)) < 1e-9 for t in core_thr), core_thr
print("cluster threshold in model (rad):", core_thr)
sdir = Path(spec["sample_dir"]); n = len(list(sdir.glob("sample_*_hr.npy")))
errs, tp, fp, fn = [], 0, 0, 0
for i in range(n):
    hr = np.load(sdir / f"sample_{i:06d}_hr.npy").astype(np.float32)
    lr = corrupt(np.load(sdir / f"sample_{i:06d}_lr.npy").astype(np.float32), kind, level,
                 seed=1000 * i + int(level * 1000) + (7 if kind == "misindex" else 0))
    flat = torch.from_numpy(lr).to(dev).reshape(-1, 4)
    with torch.enable_grad():
        sr = model.forward_sr(flat, lr_shape=tuple(lr.shape[:2]), normalize_input=True)
    sr = sr.reshape(lr.shape[0] * 4, lr.shape[1] * 4, 4).detach().cpu().numpy()
    sr = sr / np.linalg.norm(sr, axis=-1, keepdims=True)
    errs.append(float(mph.misorientation_fast(sr, hr, ops).mean()))
    hb, pb = mph.boundary_mask_fast(hr, ops, 5.0), mph.boundary_mask_fast(sr, ops, 5.0)
    tp += int((pb & hb).sum()); fp += int((pb & ~hb).sum()); fn += int((~pb & hb).sum())
P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
row = {"cluster_threshold_deg": thr, "corruption": kind, "level": level, "n": n, "mean_err_deg": float(np.mean(errs)),
       "boundary_precision": P, "boundary_recall": R, "boundary_f1": 2 * P * R / max(P + R, 1e-12)}
out = ROOT / "analysis/out/reviewer_scatter_cluster_threshold_test"; out.mkdir(parents=True, exist_ok=True)
(out / f"thr{thr:g}_{kind}{level:g}.json").write_text(json.dumps(row, indent=2)); print(row)
