#!/usr/bin/env python3
"""How fine must the decoder dictionary be? (Reviewer 2, Q3; follow-up to Q1)

The production table is an orix cubochoric sampling of the fundamental zone at 1 deg
(FCC 857,973 rows, HCP 1,714,093 rows). Here we rebuild tables at 1, 2, 4 and 8 deg,
decode the same ten fixed test feature maps (whole map at once, as in production)
with K in {1, 2} starts and 60 Adam steps (lr 0.03), and also with lookup only
(0 steps, K=1). We report symmetry-aware error to the HR reference over all
pixels, the paired change vs the production setting (1 deg, K=2), and decoder time.

Tables are cached under the scratch cache dir given as argv[2]; the production
cache is never written.
"""

from __future__ import annotations

import json
import sys
import time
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
from models.SR_4x4_from_4x1_ocrp_anchorless import CubochoricOptimizingLocalIsoDecoder  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

IDENTITY = ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
OUT = ROOT / "analysis/out/reviewer_decoder_table_resolution_sweep"

# (resolution_deg, starts, steps)
CONDITIONS = [
    (1, 2, 60), (1, 1, 60), (1, 1, 0),
    (2, 2, 60), (2, 1, 60), (2, 1, 0),
    (4, 2, 60), (4, 1, 60), (4, 1, 0),
    (8, 2, 60), (8, 1, 60), (8, 1, 0),
]


def main() -> None:
    material = sys.argv[1]
    cache_dir = Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    spec = next(m for m in MATERIALS if m["key"] == material)
    ident = next(v for v in json.loads(IDENTITY.read_text())["materials"].values()
                 if v["crystal"] == spec["crystal"])
    model, _, _, patches = load_fixed_test_patches(spec, torch.device("cuda:0"), ident)
    base_kwargs = dict(model._decoder_kwargs)
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(str(spec["symmetry"]))))

    tables: dict[int, CubochoricOptimizingLocalIsoDecoder] = {}
    results = []
    ref_err = None
    for res, starts, steps in CONDITIONS:
        if res not in tables:
            kw = dict(base_kwargs)
            kw.update(cubochoric_resolution=res, table_cache_dir=str(cache_dir / f"r{res}"))
            t0 = time.perf_counter()
            tables[res] = CubochoricOptimizingLocalIsoDecoder(**kw)
            build_s = time.perf_counter() - t0
            print(material, f"r{res}: rows={tables[res].table_feat.shape[0]} build {build_s:.1f}s", flush=True)
        dec = tables[res]
        dec.num_starts, dec.steps, dec.lr = starts, steps, float(base_kwargs.get("lr", 0.03))
        errs, times = [], []
        for p in patches:
            h, w = p["hr"].shape[:2]
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            with torch.enable_grad():
                q = model.reduce_to_fz(dec(p["features"])).detach()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
            qn = quat_normalize(q.cpu().numpy().reshape(h, w, 4))
            errs.append(float(symmetry_misorientation_degrees(qn, p["hr"], ops).mean()))
        errs = np.asarray(errs)
        if (res, starts, steps) == (1, 2, 60):
            ref_err = errs
        row = {
            "resolution_deg": res, "rows": int(dec.table_feat.shape[0]), "starts": starts,
            "steps": steps, "err_mean_deg": float(errs.mean()),
            "paired_delta_vs_prod_mean": float((errs - ref_err).mean()),
            "paired_delta_vs_prod_min": float((errs - ref_err).min()),
            "paired_delta_vs_prod_max": float((errs - ref_err).max()),
            "decoder_ms_mean": float(np.mean(times)), "per_patch_err": errs.tolist(),
        }
        results.append(row)
        print(material, {k: v for k, v in row.items() if k != "per_patch_err"}, flush=True)
        (OUT / f"{material}.json").write_text(json.dumps(
            {"material": material, "lr": dec.lr, "patches": len(patches), "results": results}, indent=2))


if __name__ == "__main__":
    main()
