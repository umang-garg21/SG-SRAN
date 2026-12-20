#!/usr/bin/env python3
"""Re-run the original manuscript timing protocol on the final paper checkpoints.

Replicates Paper/EBSD_SR_Nature_old/evals/measure_decoder_runtime.py (wall clock with
cuda synchronize, 1 warm-up + 3 repeats, test sample 0) but loads the final seed-42
checkpoints used in the paper. The original script loaded an earlier IN718 model
(iso_embedding_4x4_ocrp_anchorless_4x1clone_01, epoch 24) whose directory no longer
exists. argv[1]: fcc_in718 | hcp_ti6al4v.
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

from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS  # noqa: E402
from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402


def cuda_time(fn, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    s = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        s.append(time.perf_counter() - t0)
    return float(np.mean(s)), float(np.std(s))


def main():
    spec = next(m for m in MATERIALS if m["key"] == sys.argv[1])
    exp = Path(spec["exp_dir"])
    cfg = load_and_prepare_config(exp / "config_new.json")
    dev = torch.device("cuda")
    model = _load_model_from_checkpoint(cfg, exp / "checkpoints" / "best_model.pt", device=dev).eval()
    model._ensure_decoder()
    lr = np.load(Path(spec["sample_dir"]) / "sample_000000_lr.npy").astype(np.float32)
    lr_q = torch.from_numpy(lr).to(dev).reshape(-1, 4)
    lr_shape = tuple(lr.shape[:2])
    n_hr = lr_shape[0] * 4 * lr_shape[1] * 4

    def enc():
        with torch.no_grad():
            return model.encode(lr_q)

    f_lr = enc()

    def backbone():
        with torch.no_grad():
            return model._forward_sr_features(lr_quats=lr_q.reshape(1, -1, 4),
                                              feat_lr=f_lr.reshape(1, -1, f_lr.shape[-1]),
                                              lr_shape=lr_shape, return_aux=False)[0]

    f_hr = backbone().reshape(1, -1, f_lr.shape[-1]).detach()

    def decode():
        return model.decode(f_hr)

    def full():
        with torch.no_grad():
            f = model.encode(lr_q)
            h = model._forward_sr_features(lr_quats=lr_q.reshape(1, -1, 4), feat_lr=f.reshape(1, -1, f.shape[-1]),
                                           lr_shape=lr_shape, return_aux=False)[0]
        return model.decode(h.reshape(1, -1, f.shape[-1]).detach())

    out = {"material": spec["key"], "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "n_hr_pixels": n_hr, "decoder_starts": model.decoder.num_starts, "decoder_steps": model.decoder.steps,
           "table_rows": int(model.decoder.table_feat.shape[0])}
    for name, fn in (("encoder", enc), ("backbone", backbone), ("decoder", decode), ("end_to_end", full)):
        m, s = cuda_time(fn)
        out[f"{name}_ms_mean"], out[f"{name}_ms_sd"] = m * 1e3, s * 1e3
        print(name, round(m * 1e3, 2), "ms", flush=True)
    out["decoder_us_per_hr_pixel"] = out["decoder_ms_mean"] * 1e3 / n_hr
    d = ROOT / "analysis/out/reviewer_timing_old_protocol"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{spec['key']}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
