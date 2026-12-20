#!/usr/bin/env python3
"""Export real-data assets for the SG-SRAN project page animations.

Everything comes from the adopted IN718 model (5x5 window, 5 deg clusters, seed 42)
on held-out test slice x=104 (test sample 0). Outputs: PNG images and JSON.

Usage: python -m analysis.site.export_site_assets --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw, _load_model_from_checkpoint, _resolve_checkpoint  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402
from utils.stage_probe_utils import quat_ang_err_deg  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402

EXP = ROOT / "experiments/reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s42"
RCAN = ROOT / "experiments/IN718/seed_runs/rcan_4x4_s42/inference/test/sr_quaternions/sample_000000_sr.npy"
SLICE = 104
CROP = (201, 137)  # row, col of the 256x256 test crop inside slice x=104 (IPF match, 1e-8)
SYM = resolve_symmetry("Oh")


def hwc(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a.transpose(1, 2, 0) if a.shape[0] == 4 and a.shape[-1] != 4 else a


def norm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-8)


def ipf(q) -> np.ndarray:
    return (np.clip(render_ipf_rgb(norm(hwc(q)), SYM, "Z"), 0, 1) * 255).astype(np.uint8)


def save_png(rgb: np.ndarray, path: Path):
    Image.fromarray(rgb).save(path, optimize=True)


def mis(a, b) -> np.ndarray:
    return quat_ang_err_deg(torch.from_numpy(norm(hwc(a))), torch.from_numpy(norm(hwc(b))), sym=SYM).numpy()


def err_rgb(e: np.ndarray, vmax: float = 15.0) -> np.ndarray:
    """Misorientation error to the page's neutral ramp: background -> grey -> white at >= vmax."""
    stops = np.array([[11, 19, 17], [52, 70, 66], [150, 170, 165], [255, 255, 255]], float)
    pos = np.array([0, 0.35, 0.7, 1.0])
    t = np.clip(e / vmax, 0, 1)
    return np.stack([np.interp(t, pos, stops[:, c]) for c in range(3)], -1).astype(np.uint8)


def bicubic_up(lr, f=4):  # identical to analysis/metric_panel_with_classical.py
    return norm(zoom(lr, (f, f, 1), order=3, mode="nearest")).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("slice", "crop", "data"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    cfg = load_and_prepare_config(EXP / "config_new.json", out / "data/resolved_config.json")
    dev = torch.device("cuda")
    model = _load_model_from_checkpoint(cfg, _resolve_checkpoint(cfg, EXP, "best_model.pt"), device=dev)
    D = Path(cfg.dataset_root) / "Test"
    lr = np.load(glob.glob(f"{D}/LR_Data/*_x_block_{SLICE}.npy")[0]).astype(np.float32)
    hr = np.load(glob.glob(f"{D}/HR_Data/*_x_block_{SLICE}.npy")[0]).astype(np.float32)
    org = np.load(glob.glob(f"{D}/Original_Data/*_x_block_{SLICE}.npy")[0]).astype(np.float32)
    assert np.allclose(lr, hr[::4, ::4], atol=1e-6)

    # ---- full slice (LR = measured slice subsampled 4x4) -------------------------------
    save_png(ipf(org), out / "slice/hr_slice.png")
    save_png(ipf(org[::4, ::4]), out / "slice/lr_slice.png")

    # ---- crop: model forward with stage outputs ----------------------------------------
    lt = torch.from_numpy(lr).permute(2, 0, 1).to(dev)
    lf, ls = _flatten_quat_chw(lt)
    with torch.no_grad():
        feat_lr = model.encode(lf)
        feat_hr, hs, aux = model._forward_sr_features(lr_quats=lf, feat_lr=feat_lr, lr_shape=ls, return_aux=True)
    with torch.enable_grad():
        sr = model.decode(feat_hr).reshape(256, 256, 4).cpu().numpy()
        raw = model.decode(aux["feat_hr_raw_ocrp"]).reshape(256, 256, 4).cpu().numpy()
        enc_dec = model.decode(feat_lr).reshape(64, 64, 4).cpu().numpy()
    bic = bicubic_up(lr)
    near = np.repeat(np.repeat(lr, 4, 0), 4, 1)
    rcan = hwc(np.load(RCAN))
    ref_hr = hwc(np.load(str(RCAN).replace("_sr.npy", "_hr.npy")))
    assert np.allclose(np.abs((norm(ref_hr) * norm(hr)).sum(-1)), 1, atol=1e-4), "RCAN sample order mismatch"

    imgs = {"lr": lr, "hr": hr, "sgsran": sr, "routed": raw, "bicubic": bic, "nearest": near, "rcan": rcan, "encode_roundtrip": enc_dec}
    for k, v in imgs.items():
        save_png(ipf(v), out / f"crop/{k}.png")
    sparse = ipf(hr); keep = np.zeros((256, 256), bool); keep[::4, ::4] = True
    save_png(sparse * keep[..., None], out / "crop/lr_sparse.png")  # measured points only, skipped rows/cols black
    errs = {k: mis(imgs[k], hr) for k in ("sgsran", "routed", "bicubic", "nearest", "rcan")}
    for k, e in errs.items():
        save_png(err_rgb(e), out / f"crop/err_{k}.png")

    # feature field as colour: project 9-D features on top-3 principal axes
    F = feat_lr.cpu().numpy()
    Fc = F - F.mean(0)
    _, _, vt = np.linalg.svd(Fc, full_matrices=False)
    P = Fc @ vt[:3].T
    P = (P - np.percentile(P, 1, 0)) / (np.percentile(P, 99, 0) - np.percentile(P, 1, 0) + 1e-9)
    save_png((np.clip(P, 0, 1) * 255).astype(np.uint8).reshape(64, 64, 3), out / "crop/features.png")

    # ---- routing detail -----------------------------------------------------------------
    smask = aux["slot_mask"].cpu().numpy()            # (4096, 6, 25) membership of each 5x5 member in each slot
    cid = np.where(smask.any(1), smask.argmax(1), -1)  # (4096, 25) slot index of each member, -1 if none
    valid = aux["slot_valid"].cpu().numpy()           # (4096, 6)
    owner = aux["owner_idx"].cpu().numpy()            # (4096, 16) slot chosen by each HR sub-pixel
    nslots = (valid > 0.5).sum(1).reshape(64, 64)
    import matplotlib
    tab = (np.array(matplotlib.colormaps["Greys"](np.linspace(0.15, 0.95, 6)))[:, :3] * 255).astype(np.uint8)
    save_png(tab[np.clip(nslots - 1, 0, 5)], out / "crop/slot_count.png")
    lr_rgb = ipf(lr)
    sr_rgb = ipf(sr)
    hr_rgb = ipf(hr)
    # pick the 12x12 LR region with most multi-slot pixels (boundary rich), away from edges
    best, bij = -1, (26, 26)
    for i in range(4, 64 - 16):
        for j in range(4, 64 - 16):
            s = (nslots[i:i + 12, j:j + 12] > 1).sum()
            if s > best:
                best, bij = s, (i, j)
    i0, j0 = bij
    cells = []
    for i in range(i0, i0 + 12):
        for j in range(j0, j0 + 12):
            n = i * 64 + j
            mem = [int(cid[n, t]) for t in range(25)]  # row-major 5x5, centre = index 12
            cells.append({
                "i": i, "j": j, "members": mem, "owner": [int(x) for x in owner[n]],
                "nslots": int(nslots[i, j]),
            })
    route = {
        "region_lr": [i0, j0, 12, 12],
        "window": 5, "scale": 4, "max_slots": 6,
        "cells": cells,
        "lr_rgb": lr_rgb.tolist(), "sr_rgb": sr_rgb[i0 * 4:(i0 + 12) * 4, j0 * 4:(j0 + 12) * 4].tolist(),
        "hr_rgb": hr_rgb[i0 * 4:(i0 + 12) * 4, j0 * 4:(j0 + 12) * 4].tolist(),
    }
    (out / "data/routing.json").write_text(json.dumps(route, separators=(",", ":")))

    # ---- boundary profile ---------------------------------------------------------------
    nb = mis(hr[:, 1:], hr[:, :-1]) > 5.0  # HR boundary crossings along each row
    row = int(np.argmax(nb.sum(1)))
    prof = {k: errs[k][row].round(2).tolist() for k in ("bicubic", "rcan", "sgsran")}
    prof.update(row=row, hr_rgb=hr_rgb[row].tolist(), bicubic_rgb=ipf(bic)[row].tolist(), sgsran_rgb=sr_rgb[row].tolist(),
                rcan_rgb=ipf(rcan)[row].tolist())
    (out / "data/boundary_profile.json").write_text(json.dumps(prof, separators=(",", ":")))

    # ---- symmetry demo ------------------------------------------------------------------
    rng = np.random.default_rng(7)
    q0 = norm(rng.normal(size=4).astype(np.float32))
    proper = np.asarray(resolve_symmetry("O").data, dtype=np.float32)  # 24 proper rotations

    def qmul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                         w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], np.float32)

    copies = np.stack([norm(qmul(g, q0)) for g in proper])
    with torch.no_grad():
        fc = model.encode(torch.from_numpy(copies).to(dev)).cpu().numpy()
        # averaging: two copies of (almost) the same orientation
        small = np.array([np.cos(np.deg2rad(1) / 2), np.sin(np.deg2rad(1) / 2), 0, 0], np.float32)
        qa, qb = q0, norm(qmul(proper[5], qmul(q0, small)))
        qmean = norm((qa + qb) / 2)
        fa, fb = model.encode(torch.from_numpy(np.stack([qa, qb])).to(dev))
    with torch.enable_grad():
        qdec = model.decode(((fa + fb) / 2)[None]).cpu().numpy()[0]
    truth = norm(qmul(q0, np.array([np.cos(np.deg2rad(0.5) / 2), np.sin(np.deg2rad(0.5) / 2), 0, 0], np.float32)))
    sym = {
        "quats": copies.round(4).tolist(), "features": fc.round(4).tolist(),
        "feature_spread": float(np.abs(fc - fc[0]).max()),
        "avg": {"qa": qa.tolist(), "qb": qb.tolist(), "misori_ab_deg": float(mis(qa[None, None], qb[None, None])[0, 0]),
                "quat_mean_error_deg": float(mis(qmean[None, None], truth[None, None])[0, 0]),
                "feature_mean_error_deg": float(mis(qdec[None, None], truth[None, None])[0, 0]),
                "quat_mean": qmean.tolist(), "feature_mean_decoded": qdec.tolist()},
    }
    (out / "data/symmetry.json").write_text(json.dumps(sym, separators=(",", ":")))

    # ---- numbers for this crop ------------------------------------------------------------
    stats = {k: {"mean_deg": float(e.mean()), "median_deg": float(np.median(e))} for k, e in errs.items()}
    stats["encode_roundtrip_mean_deg"] = float(mis(enc_dec, lr).mean())
    stats.update(slice=SLICE, crop=list(CROP), crop_size=256, slice_shape=list(org.shape[:2]),
                 routing_region_lr=[i0, j0, 12, 12], profile_row=row,
                 checkpoint=str(EXP / "checkpoints/best_model.pt"))
    (out / "data/crop_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
