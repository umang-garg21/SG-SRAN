#!/usr/bin/env python3
"""Does the production decoder's batch size affect accuracy? (follow-up to R2-01/R2-02)

The decoder refines all pixels of a map jointly with Adam on the batch-mean feature
loss, so each pixel's gradient is scaled by 1/(pixels x starts) and Adam's epsilon makes
the effective step size depend on how many pixels are decoded together. This script
decodes the same ten fixed IN718 test feature maps (production K=2, full dictionary)
either whole (production) or in independent chunks of 1,024 or 4,096 pixels, and
compares symmetry-aware error to the HR reference over all pixels.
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
OUT = ROOT / "analysis/out/reviewer_decoder_batch_size_check"


def decode(model, feats: torch.Tensor, chunk: int | None) -> np.ndarray:
    parts = [feats] if chunk is None else list(torch.split(feats, chunk))
    out = []
    for f in parts:
        with torch.enable_grad():
            out.append(model.reduce_to_fz(model.decoder(f)).detach())
    return torch.cat(out).cpu().numpy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = sys.argv[1] if len(sys.argv) > 1 else "fcc_in718"
    spec = next(m for m in MATERIALS if m["key"] == material)
    ident = next(v for v in json.loads(IDENTITY.read_text())["materials"].values() if v["crystal"] == spec["crystal"])
    model, _, _, patches = load_fixed_test_patches(spec, torch.device("cuda:0"), ident)
    model.decoder = model._build_decoder()
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(str(spec["symmetry"]))))
    res = {}
    for chunk in (None, 4096, 1024):
        errs = []
        for p in patches:
            h, w = p["hr"].shape[:2]
            q = quat_normalize(decode(model, p["features"], chunk).reshape(h, w, 4))
            errs.append(float(symmetry_misorientation_degrees(q, p["hr"], ops).mean()))
        res["full_map" if chunk is None else f"chunk_{chunk}"] = {
            "mean_err_deg_over_patches": float(np.mean(errs)), "per_patch": errs}
        print(chunk, np.mean(errs), flush=True)
    (OUT / f"{material}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
