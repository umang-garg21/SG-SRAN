#!/usr/bin/env python3
"""SG-SRAN output on the two outer faces of the IN718 volume, for every x-slice.

For each slice, the model runs on an edge strip of the 4x-subsampled slice (STRIP LR pixels deep)
and only the outermost HR row (z=0) and column (y=last) are decoded. The receptive field is a few LR
pixels, so this matches full-slice inference; --check compares against full slices already computed.
"""
import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.site.sr_volume import EXP, slice_paths
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw, _load_model_from_checkpoint, _resolve_checkpoint
from training.config_utils import load_and_prepare_config

STRIP = 16


def strip_feats(model, q_lr):
    t = torch.from_numpy(np.ascontiguousarray(q_lr)).permute(2, 0, 1).cuda()
    lf, ls = _flatten_quat_chw(t)
    with torch.no_grad():
        fh, hs = model._forward_sr_features(lr_quats=lf, feat_lr=model.encode(lf), lr_shape=ls)[:2]
    return fh.reshape(hs[0], hs[1], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--full_dir", default=None, help="dir of full-slice SR to check against")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = load_and_prepare_config(EXP / "config_new.json", out / "resolved_faces.json")
    model = _load_model_from_checkpoint(cfg, _resolve_checkpoint(cfg, EXP, "best_model.pt"), device=torch.device("cuda"))
    P = slice_paths(cfg.dataset_root)
    tops, sides = [], []
    for k, p in P.items():
        org = np.load(p).astype(np.float32)
        H, W = org.shape[:2]
        lo = org[::4, ::4]
        ft = strip_feats(model, lo[:STRIP])                 # top strip -> HR row 0
        tops.append(ft[0, :W])
        fs = strip_feats(model, lo[:, -STRIP:])             # right strip -> HR last column
        # HR column for y = W-1: LR col index (W-1)//4 sits at strip position
        lr_col = (W - 1) // 4 - (lo.shape[1] - STRIP)
        sides.append(fs[:H, lr_col * 4 + (W - 1) % 4])
    F = torch.cat([torch.cat(tops), torch.cat(sides)])
    qs = []
    with torch.enable_grad():
        for c in torch.split(F, 65536):
            qs.append(model.decode(c).detach().cpu().numpy())
    q = np.concatenate(qs)
    n = len(P)
    H, W = 526, 393
    top = q[: n * W].reshape(n, W, 4)
    side = q[n * W:].reshape(n, H, 4)
    np.save(out / "sr_top.npy", top.astype(np.float32))
    np.save(out / "sr_side.npy", side.astype(np.float32))
    rep = {}
    if a.full_dir:
        from analysis.site.export_site_assets import mis
        for f in sorted(glob.glob(f"{a.full_dir}/sr_x*.npy")):
            k = int(re.search(r"sr_x(\d+)", f).group(1))
            full = np.load(f).astype(np.float32)
            rep[k] = [float(mis(full[0:1], top[k][None]).max()), float(mis(full[:, -1][None], side[k][None]).max())]
        (out / "faces_check.json").write_text(json.dumps(rep, indent=0))
        print("max face deviation vs full-slice SR (deg):", max(max(v) for v in rep.values()))


if __name__ == "__main__":
    main()
