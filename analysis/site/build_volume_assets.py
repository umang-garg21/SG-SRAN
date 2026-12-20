#!/usr/bin/env python3
"""Render IPF-Z faces and cut slices of the IN718 volume (HR measured, LR input, SG-SRAN output).

Volume axes: x = slice index (549), rows = z (526), cols = y (393).
Faces for a CSS 3D box: front = x-slice at the cut (rows z, cols y), top = z=0 plane (rows x, cols y),
side = y=392 plane saved as rows z, cols x.
LR = every 4th row and column of each x-slice (the model input), shown as the sampling grid:
measured points keep their colour, skipped rows and columns are black.
"""
import argparse, glob, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DS = "/data/home/umang/Materials/Materials_data_mount/datasets/IN718_QSR_x4"


def paths():
    d = {}
    for f in glob.glob(f"{DS}/*/Original_Data/*_x_block_*.npy"):
        d[int(re.search(r"_x_block_(\d+)\.npy$", f).group(1))] = f
    return dict(sorted(d.items()))


def ipf(q):
    from utils.symmetry_utils import resolve_symmetry
    from visualization.ipf_render import render_ipf_rgb
    q = np.asarray(q, np.float32)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-8)
    return (np.clip(render_ipf_rgb(q, resolve_symmetry("Oh"), "Z"), 0, 1) * 255).astype(np.uint8)


def lr_expand(q):  # model input, displayed as 4x4 blocks
    lo = q[::4, ::4]
    return np.repeat(np.repeat(lo, 4, 0), 4, 1)[: q.shape[0], : q.shape[1]]


def sparse_mask(shape, row_step=4, col_step=4):
    m = np.zeros(shape[:2], bool)
    m[::row_step, ::col_step] = True
    return m


def load(kind, k, P, SR):
    hr = np.load(P[k]).astype(np.float32)
    if kind in ("hr", "lr"):
        return hr
    return np.load(f"{SR}/sr_x{k:03d}.npy").astype(np.float32)


def planes(args):
    kind, k, P, SR = args
    v = load(kind, k, P, SR)
    return v[0, :, :], v[:, -1, :]  # z=0 row (y,4), y=392 column (z,4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr", required=True, help="dir with full-slice sr_x###.npy for the cut slices")
    ap.add_argument("--faces", required=True, help="dir with sr_top.npy / sr_side.npy from sr_faces.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncut", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = paths()
    ks = list(P)
    assert ks == list(range(549)), "volume slices must be contiguous"
    cuts = sorted(set(np.linspace(0, 548, a.ncut).round().astype(int).tolist()) | {104})
    meta = {"shape_xzy": [549, 526, 393], "cuts": cuts, "demo_slice": 104, "kinds": ["hr", "lr", "sr"]}
    with Pool(16) as pool:
        for kind in ("hr", "lr", "sr"):
            if kind == "sr":
                top = np.load(f"{a.faces}/sr_top.npy"); side = np.load(f"{a.faces}/sr_side.npy")
            else:
                res = pool.map(planes, [(kind, k, P, a.sr) for k in ks])
                top = np.stack([r[0] for r in res])      # (x, y, 4)
                side = np.stack([r[1] for r in res])     # (x, z, 4)
            ti, si = ipf(top), ipf(side)
            if kind == "lr":   # every x-slice is acquired, but only every 4th y (top) / z (side) within it
                ti = ti * sparse_mask(ti.shape, 1, 4)[..., None]
                si = si * sparse_mask(si.shape, 1, 4)[..., None]
            lossless = kind == "lr"  # keep the 1-pixel sampling grid crisp
            Image.fromarray(ti).save(out / f"{kind}_top.webp", quality=82, lossless=lossless)
            Image.fromarray(si.transpose(1, 0, 2)).save(out / f"{kind}_side.webp", quality=82, lossless=lossless)
            for k in cuts:
                im = ipf(load(kind, k, P, a.sr))
                if kind == "lr":
                    im = im * sparse_mask(im.shape)[..., None]
                Image.fromarray(im).save(out / f"{kind}_x{k:03d}.webp", quality=82, lossless=lossless)
            print(kind, "done", flush=True)
    (out / "volume.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
