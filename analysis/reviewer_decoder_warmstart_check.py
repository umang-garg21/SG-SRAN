#!/usr/bin/env python3
"""Search-free warm starts and longer refinement (Reviewer 2, Q1 and Q2).

Q1 asks whether dropping the second start just shifts cost into the optimization.
Q2 suggests warm-starting from spatial neighbours. Here, on the same ten fixed test
feature maps (whole map decoded at once, 60 Adam steps at lr 0.03 unless stated), we
compare:

  prod_K2        production: 2 nearest rows of the 1-deg cubochoric table
  table_K1_s120  1 table start, 120 steps (is the second start replaceable by steps?)
  lr_K1/K2/K4    NO dictionary search: seeds are the observed LR orientations at the
                 1, 2 or 4 nearest retained sites (HR pixel (y,x) lies in the LR cell
                 spanned by sites (4i,4j)..(4i+4,4j+4)); these are model inputs.

Reported per setting: mean symmetry-aware error to HR over all pixels, paired delta
vs prod_K2, fraction of pixels whose error is >0.5 deg worse than prod_K2, final
feature residual and decoder CUDA time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees  # noqa: E402
from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS, load_fixed_test_patches, quat_normalize,
)
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

IDENTITY = ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
OUT = ROOT / "analysis/out/reviewer_decoder_warmstart_check"


def refine(dec, feat: torch.Tensor, q0: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Production refinement loop (models/SR_4x4_from_4x1_ocrp_anchorless.py) from given seeds."""
    bsz, k, _ = q0.shape
    cdim = feat.shape[1]
    norm = lambda q: q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)  # noqa: E731
    with torch.enable_grad():
        u = torch.nn.Parameter(q0.clone())
        opt = torch.optim.Adam([u], lr=dec.lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            fp = dec._encode_target_features(norm(u).reshape(bsz * k, 4)).reshape(bsz, k, cdim)
            loss = (fp - feat.unsqueeze(1)).pow(2).mean(dim=-1).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        q = norm(u)
        fp = dec._encode_target_features(q.reshape(bsz * k, 4)).reshape(bsz, k, cdim)
        lp = (fp - feat.unsqueeze(1)).pow(2).mean(dim=-1)
        best = lp.argmin(dim=1)
        idx = torch.arange(bsz, device=feat.device)
        return q[idx, best], lp[idx, best]


def lr_seeds(hr_q: np.ndarray, k: int, device) -> torch.Tensor:
    """Seeds from the k nearest retained LR sites (the observed input orientations)."""
    h, w = hr_q.shape[:2]
    lr = hr_q[::4, ::4]                      # retained sites (4i, 4j) == LR input
    hl, wl = lr.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    i0, j0 = yy // 4, xx // 4
    cands, dists = [], []
    for di in (0, 1):
        for dj in (0, 1):
            ii, jj = np.minimum(i0 + di, hl - 1), np.minimum(j0 + dj, wl - 1)
            cands.append(lr[ii, jj])
            dists.append((4 * (i0 + di) - yy) ** 2 + (4 * (j0 + dj) - xx) ** 2)
    cands = np.stack(cands, axis=2)          # h, w, 4, 4
    order = np.argsort(np.stack(dists, axis=2), axis=2, kind="stable")[..., :k]
    seeds = np.take_along_axis(cands, order[..., None], axis=2)
    return torch.as_tensor(seeds.reshape(h * w, k, 4), dtype=torch.float32, device=device)


def main() -> None:
    material = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    spec = next(m for m in MATERIALS if m["key"] == material)
    ident = next(v for v in json.loads(IDENTITY.read_text())["materials"].values()
                 if v["crystal"] == spec["crystal"])
    model, _, _, patches = load_fixed_test_patches(spec, torch.device("cuda:0"), ident)
    dec = model._build_decoder()
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(str(spec["symmetry"]))))

    def table_seeds(feat, k):
        dec.num_starts = k
        with torch.no_grad():
            return dec.table_quats[dec._nearest_seed_indices(feat)]

    settings = {
        "prod_K2": lambda p, f: (table_seeds(f, 2), 60),
        "table_K1_s120": lambda p, f: (table_seeds(f, 1), 120),
        "lr_K1": lambda p, f: (lr_seeds(p["hr"], 1, f.device), 60),
        "lr_K2": lambda p, f: (lr_seeds(p["hr"], 2, f.device), 60),
        "lr_K4": lambda p, f: (lr_seeds(p["hr"], 4, f.device), 60),
    }
    per = {k: {"err": [], "ms": [], "res": [], "worse": [], "pix_err": []} for k in settings}
    for pi, p in enumerate(patches):
        h, w = p["hr"].shape[:2]
        feat = p["features"].detach().to(dec.table_feat.device, torch.float32)
        for name, make in settings.items():
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            seeds, steps = make(p, feat)
            q, lp = refine(dec, feat, seeds, steps)
            q = model.reduce_to_fz(q).detach()
            e1.record()
            torch.cuda.synchronize()
            ang = symmetry_misorientation_degrees(quat_normalize(q.cpu().numpy().reshape(h, w, 4)), p["hr"], ops)
            per[name]["pix_err"] = ang
            per[name]["err"].append(float(ang.mean()))
            per[name]["ms"].append(e0.elapsed_time(e1))
            per[name]["res"].append(float(lp.sqrt().mean()))
        ref = per["prod_K2"]["pix_err"]
        for name in settings:
            per[name]["worse"].append(float((per[name]["pix_err"] - ref > 0.5).mean()))
        print(material, pi, {n: round(per[n]["err"][-1], 4) for n in settings}, flush=True)

    ref = np.asarray(per["prod_K2"]["err"])
    rows = []
    for name in settings:
        e = np.asarray(per[name]["err"])
        rows.append({
            "setting": name, "err_mean_deg": float(e.mean()),
            "paired_delta_mean": float((e - ref).mean()), "paired_delta_min": float((e - ref).min()),
            "paired_delta_max": float((e - ref).max()),
            "frac_pixels_worse_gt_0p5deg": float(np.mean(per[name]["worse"])),
            "rms_feature_residual": float(np.mean(per[name]["res"])),
            "decoder_ms_mean": float(np.mean(per[name]["ms"][1:] or per[name]["ms"])),
            "per_patch_err": e.tolist(),
        })
        print(material, {k: v for k, v in rows[-1].items() if k != "per_patch_err"}, flush=True)
    (OUT / f"{material}.json").write_text(json.dumps({"material": material, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
