#!/usr/bin/env python3
"""Super-resolve every x-slice of the IN718 volume with the adopted SG-SRAN model.

LR input = measured slice subsampled 4x4 in-plane; output cropped to the slice size.
Usage: python -m analysis.site.sr_volume --shard i --nshards n --out DIR
"""
import argparse, glob, os, re, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw, _load_model_from_checkpoint, _resolve_checkpoint
from training.config_utils import load_and_prepare_config

EXP = Path(__file__).resolve().parents[2] / "experiments/reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s42"


def slice_paths(root):
    out = {}
    for f in glob.glob(f"{root}/*/Original_Data/*_x_block_*.npy"):
        out[int(re.search(r"_x_block_(\d+)\.npy$", f).group(1))] = f
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", type=str, default=None, help="comma-separated slice indices")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = load_and_prepare_config(EXP / "config_new.json", out / f"resolved_{a.shard}.json")
    model = _load_model_from_checkpoint(cfg, _resolve_checkpoint(cfg, EXP, "best_model.pt"), device=torch.device("cuda"))
    paths = slice_paths(cfg.dataset_root)
    keys = [int(x) for x in a.only.split(",")] if a.only else list(paths)
    for k in keys[a.shard::a.nshards]:
        dst = out / f"sr_x{k:03d}.npy"
        if dst.exists():
            continue
        org = np.load(paths[k])
        lr = torch.from_numpy(np.ascontiguousarray(org[::4, ::4])).permute(2, 0, 1).cuda()
        lf, ls = _flatten_quat_chw(lr)
        with torch.no_grad():
            feat = model.encode(lf)
            fh, hs = model._forward_sr_features(lr_quats=lf, feat_lr=feat, lr_shape=ls)[:2]
        q = model.decode(fh).reshape(hs[0], hs[1], 4)[: org.shape[0], : org.shape[1]]
        np.save(dst.with_suffix(".tmp.npy"), q.detach().cpu().numpy().astype(np.float16))
        os.replace(dst.with_suffix(".tmp.npy"), dst)
        print(k, flush=True)


if __name__ == "__main__":
    main()
