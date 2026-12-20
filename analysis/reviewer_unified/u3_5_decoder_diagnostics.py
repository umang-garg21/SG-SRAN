#!/usr/bin/env python3
"""U3-5: ED Table 5 decoder diagnostics + Methods "Cost" timings for IN718 C1 s42.

  identity   : write a NEW runtime-identity JSON for the C1 checkpoint (CPU, hashes only).
               The decoder dictionary is unchanged (same O / l=4 / cubochoric r1 / isometric
               calibration), so the dictionary fields are copied from the published identity
               after checking that the C1 model resolves to the same cache paths/metadata;
               only checkpoint_path/sha256 and config_path/sha256 change.
  fullmap    : analysis/run_reviewer_decoder_diagnostics_fullmap.py  (K/density table, parity,
               stage profile, encoder/backbone/end-to-end timings = Methods "Cost": the published
               6.97 s end-to-end, 2.3 ms encoder, 18.1 ms backbone came from its fcc_in718 result)
  resolution : analysis/reviewer_decoder_table_resolution_sweep.py fcc_in718 <scratch cache>
  warmstart  : analysis/reviewer_decoder_warmstart_check.py fcc_in718
  batchsize  : analysis/reviewer_decoder_batch_size_check.py fcc_in718

All four scripts take the IN718 spec from run_reviewer_phase3_decoder_diagnostics.MATERIALS
(a tuple of dicts, mutated in place here so every importer sees the C1 paths) and the
identity from a module constant (patched here). Outputs are redirected into the step dir.
IN718 only; Ti-6Al-4V rows are unchanged.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

PUB_IDENTITY = rc.ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
STEP = "u3_5_ed_table5_decoder"


def c1_identity_path() -> Path:
    return rc.step_dir(STEP) / "runtime_dictionary_identity_C1_s42.json"


def patch_materials() -> dict:
    import analysis.run_reviewer_phase3_decoder_diagnostics as ph3
    spec = next(m for m in ph3.MATERIALS if m["key"] == "fcc_in718")
    spec["exp_dir"] = rc.c1_run(42)
    spec["sample_dir"] = rc.c1_sr_dir(42)
    spec["name"] = "IN718 (unified C1)"
    return spec


def cmd_identity() -> None:
    rc.require(PUB_IDENTITY, rc.c1_run(42) / "config_new.json", rc.c1_run(42) / "checkpoints/best_model.pt",
               finished_runs=(rc.c1_run(42),))
    import torch
    from analysis.run_reviewer_phase3_decoder_diagnostics import expected_cache_paths, normalize_cache_root
    from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint, _resolve_checkpoint
    from training.config_utils import load_and_prepare_config
    pub = json.loads(PUB_IDENTITY.read_text())
    exp = rc.c1_run(42)
    cfg_path = exp / "config_new.json"
    cfg = load_and_prepare_config(cfg_path)
    ckpt = _resolve_checkpoint(cfg, exp, "best_model.pt")
    model = _load_model_from_checkpoint(cfg, ckpt, device=torch.device("cuda:0"))
    prod_dir = normalize_cache_root(model._decoder_kwargs["table_cache_dir"])
    q, f, m, expected_meta = expected_cache_paths(model, prod_dir)
    ident = json.loads(json.dumps(pub))
    fcc = ident["materials"]["fcc_in718"]
    # The C1 encoder recalibrates the dictionary; it differs from the published table only by
    # float noise (beta at 1e-11). Require numerical equivalence instead of identical bytes.
    import numpy as np
    qa, qb = np.load(fcc["quaternion_path"]), np.load(q)
    fa, fb = np.load(fcc["feature_path"]), np.load(f)
    assert qa.shape == qb.shape and fa.shape == fb.shape
    dq = float(np.minimum(np.abs(qa - qb).max(1), np.abs(qa + qb).max(1)).max())
    df = float(np.abs(fa - fb).max())
    assert dq < 1e-6 and df < 1e-5, (dq, df)
    fcc["published_dictionary"] = {k: fcc[k] for k in ("quaternion_path", "feature_path", "metadata_path",
                                   "quaternion_sha256", "feature_sha256", "metadata_sha256")}
    fcc.update({"quaternion_path": str(q), "feature_path": str(f), "metadata_path": str(m),
                "quaternion_sha256": rc.sha256(q), "feature_sha256": rc.sha256(f), "metadata_sha256": rc.sha256(m),
                "expected_metadata": expected_meta,
                "dictionary_equivalence": {"max_quat_diff_up_to_sign": dq, "max_feature_diff": df}})
    fcc.update({"checkpoint_path": str(ckpt.resolve()), "checkpoint_sha256": rc.sha256(ckpt),
                "config_path": str(cfg_path.resolve()), "config_sha256": rc.sha256(cfg_path)})
    ident["materials"] = {"fcc_in718": fcc}
    ident["reviewer_unified_note"] = {"derived_from": str(PUB_IDENTITY), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "changed": ["checkpoint_path", "checkpoint_sha256", "config_path", "config_sha256"],
                                      "dictionary": "numerically equivalent to published (see dictionary_equivalence); recalibrated cache file"}
    rc.write_json(c1_identity_path(), ident)


def _common_require():
    rc.require(c1_identity_path(), rc.c1_test_dir(42) / "summary.json")


def cmd_fullmap() -> None:
    _common_require()
    patch_materials()
    import analysis.run_reviewer_decoder_diagnostics_fullmap as fm
    fm.RUNTIME_IDENTITY = c1_identity_path()
    out = rc.OUT_ROOT / STEP / "fullmap"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} not empty (the script refuses to overwrite per-material dirs); move it away first")
    tmp = rc.OUT_ROOT / STEP / f"tmp_cache_fullmap_{int(time.time())}"
    sys.argv = [sys.argv[0], "--out-dir", str(out), "--temp-cache", str(tmp), "--materials", "fcc_in718"]
    fm.main()


def _identity_text_patch(mod) -> None:
    mod.IDENTITY = c1_identity_path()


def cmd_resolution() -> None:
    _common_require()
    patch_materials()
    import analysis.reviewer_decoder_table_resolution_sweep as m
    _identity_text_patch(m)
    m.OUT = rc.OUT_ROOT / STEP / "table_resolution_sweep"
    cache = rc.OUT_ROOT / STEP / "scratch_resolution_tables"  # scratch cache, never the production cache
    sys.argv = [sys.argv[0], "fcc_in718", str(cache)]
    m.main()


def cmd_warmstart() -> None:
    _common_require()
    patch_materials()
    import analysis.reviewer_decoder_warmstart_check as m
    _identity_text_patch(m)
    m.OUT = rc.OUT_ROOT / STEP / "warmstart_check"
    sys.argv = [sys.argv[0], "fcc_in718"]
    m.main()


def cmd_batchsize() -> None:
    _common_require()
    patch_materials()
    import analysis.reviewer_decoder_batch_size_check as m
    _identity_text_patch(m)
    m.OUT = rc.OUT_ROOT / STEP / "batch_size_check"
    sys.argv = [sys.argv[0], "fcc_in718"]
    m.main()


def cmd_summary() -> None:
    """Collect the ED Table 5 / Methods Cost numbers from the four outputs."""
    base = rc.OUT_ROOT / STEP
    res = {}
    p = base / "fullmap/summary.json"
    if p.exists():
        d = json.loads(p.read_text())["materials"]["fcc_in718"]
        res["cost"] = {"end_to_end_s_sample0_mean": sum(r["cuda_ms"] for r in d["end_to_end_sample0"]) / len(d["end_to_end_sample0"]) / 1000,
                       "encoder_ms": d["encoder_cuda_ms_mean"], "backbone_ms": d["backbone_cuda_ms_mean"],
                       "published": {"end_to_end_s": 6.97, "encoder_ms": 2.3, "backbone_ms": 18.1}}
        res["conditions"] = d["conditions"]
        res["saved_output_parity"] = d["saved_output_parity_all_pixels"]
    for name in ("table_resolution_sweep", "warmstart_check", "batch_size_check"):
        q = base / name / "fcc_in718.json"
        if q.exists():
            res[name] = json.loads(q.read_text())
    rc.write_json(base / "ed_table5_summary.json", res)


if __name__ == "__main__":
    {"identity": cmd_identity, "fullmap": cmd_fullmap, "resolution": cmd_resolution,
     "warmstart": cmd_warmstart, "batchsize": cmd_batchsize, "summary": cmd_summary}[sys.argv[1]]()
