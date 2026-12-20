#!/usr/bin/env python3
"""Full-map decoder diagnostics for Reviewer 2 (R2-01b/c, R2-02a/b, R2-03, R2-04).

For both final seed-42 OCRP checkpoints (IN718/FCC, Ti-6Al-4V/HCP) and the ten
fixed Test-loader patches (sample_id 0-9):

1. Verify that production decoding (K=2, full dictionary) of the full pre-decoder
   feature map reproduces the saved SR maps at every HR pixel.
2. Decode the full feature map under five settings: K=1/2/4 starts at full
   dictionary density, and K=2 at nested 25%/50% cubochoric-stratified density.
   Report symmetry-aware angular error to HR over all pixels and over
   non-retained pixels, feature residuals, and paired differences against K2_full.
3. Time each decode (CUDA events), profile pairwise distance / top-k merge /
   local refinement on the full sample-0 map, time encoder, feature backbone and
   end-to-end forward_sr, and time a cold dictionary build plus three warm reloads.
4. Quantify the batch-composition sensitivity of the decoder (decoding 1,024
   sampled sites alone versus as part of the full map).

Decoding is always done on the whole map because the decoder minimises the
batch-mean loss with Adam, so its output depends on batch composition.
No training; production caches are read-only (hash-checked before/after).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS,
    condition_list,
    configure_dictionary,
    expected_cache_paths,
    install_profiled_decoder_forward,
    install_profiled_seed_search,
    load_fixed_test_patches,
    normalize_cache_root,
    quat_normalize,

    timed_cuda_and_wall_call,
    timed_cuda_call,
    write_csv,
    write_json,
    append_jsonl,
)
from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.prepare_cubochoric_stratified_dictionaries import TABLES, sha256  # noqa: E402
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees  # noqa: E402
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

PH3 = ROOT / "analysis/out/reviewer_phase3"
ROW_ARCHIVE = PH3 / "cubochoric_stratified_row_indices_20261216_attempt5.npz"
RUNTIME_IDENTITY = PH3 / "runtime_dictionary_identity_cuda1_20261216_attempt5.json"
SAVED_TOL_DEG = 0.02


def stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64).ravel()
    return {
        f"{prefix}_mean": float(v.mean()),
        f"{prefix}_median": float(np.median(v)),
        f"{prefix}_p95": float(np.percentile(v, 95)),
        f"{prefix}_max": float(v.max()),
    }


def stage_profile(model, features: list[torch.Tensor], condition: dict) -> dict:
    """CUDA time per named decoder stage (record_function ranges installed by the
    profiled decoder methods). Uses device_time_total (torch>=2.4) or cuda_time_total."""
    from torch.profiler import ProfilerActivity, profile, record_function

    names = ("pairwise_feature_distance", "topk_merge", "local_refinement", "decoder_diagnostic_total")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("decoder_diagnostic_total"):
            for feat in features:
                with torch.enable_grad():
                    _ = model.decoder(feat)
    torch.cuda.synchronize()
    totals = {}
    for ev in prof.key_averages():
        if ev.key in names:
            t = getattr(ev, "device_time_total", None)
            if t is None:
                t = getattr(ev, "cuda_time_total")
            totals[ev.key] = float(t) / 1000.0
    search = totals.get("pairwise_feature_distance", 0.0) + totals.get("topk_merge", 0.0)
    return {
        "condition": condition["key"], "starts": condition["starts"], "dictionary_rows": condition["row_count"],
        "query_count": int(sum(int(f.shape[0]) for f in features)),
        "pairwise_feature_distance_cuda_ms": totals.get("pairwise_feature_distance"),
        "topk_merge_cuda_ms": totals.get("topk_merge"),
        "local_refinement_cuda_ms": totals.get("local_refinement"),
        "seed_search_cuda_ms": search,
        "decoder_total_cuda_ms": totals.get("decoder_diagnostic_total"),
    }


def decode_full(model, features: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        q = model.decoder(features)
    return model.reduce_to_fz(q)


def run_material(spec, args, identity, rows_archive, out_root: Path) -> dict:
    key = str(spec["key"])
    out = out_root / key
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    t0 = time.monotonic()

    model, cfg, checkpoint, patches = load_fixed_test_patches(spec, device, identity)
    hr_h, hr_w = patches[0]["hr"].shape[:2]
    retained = np.zeros((hr_h, hr_w), dtype=bool)
    retained[::4, ::4] = True
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(str(spec["symmetry"]))))

    # Production cache identity (read-only).
    production_dir = normalize_cache_root(model._decoder_kwargs["table_cache_dir"])
    prod_q, prod_feat, prod_meta, _ = expected_cache_paths(model, production_dir)
    prod_hash_before = {p.name: sha256(p) for p in (prod_q, prod_feat, prod_meta)}
    assert prod_hash_before[prod_q.name] == identity["quaternion_sha256"]
    assert prod_hash_before[prod_feat.name] == identity["feature_sha256"]

    # Cold build + three warm reloads into a fresh temporary cache.
    tmp_cache = args.temp_cache / key
    tmp_cache.mkdir(parents=True, exist_ok=False)
    model._decoder_kwargs["table_cache_dir"] = str(tmp_cache)
    torch.cuda.synchronize()
    tb = time.perf_counter()
    decoder = model._build_decoder()
    torch.cuda.synchronize()
    build_s = time.perf_counter() - tb
    ref_q = torch.from_numpy(np.load(prod_q)).to(device)
    ref_f = torch.from_numpy(np.load(prod_feat)).to(device)
    build_diff = {
        "quaternion_max_abs": float((ref_q - decoder.table_quats).abs().max()),
        "feature_max_abs": float((ref_f - decoder.table_feat).abs().max()),
    }
    del ref_q, ref_f
    reload_s = []
    for _ in range(3):
        del decoder
        model.decoder = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        tr = time.perf_counter()
        decoder = model._build_decoder()
        torch.cuda.synchronize()
        reload_s.append(time.perf_counter() - tr)
    del decoder
    torch.cuda.empty_cache()
    model._decoder_kwargs["table_cache_dir"] = str(production_dir)
    decoder = model._build_decoder()
    model.decoder = decoder
    assert decoder.num_starts == 2 and decoder.steps == 60 and decoder.max_table_rows is None
    full_q = decoder.table_quats.detach()
    full_f = decoder.table_feat.detach()
    table_bytes = int(full_q.numel() * 4 + full_f.numel() * 4)
    dictionary = {
        "rows": int(full_f.shape[0]),
        "feature_dim": int(full_f.shape[1]),
        "table_bytes_float32": table_bytes,
        "cold_build_wall_s": build_s,
        "warm_reload_wall_s": reload_s,
        "fresh_vs_production_max_abs_diff": build_diff,
    }
    print(f"{key}: dictionary {dictionary}", flush=True)

    # Saved-output parity: production K2_full on full maps, every pixel.
    configure_dictionary(decoder, full_q, full_f, None, 2)
    _ = decode_full(model, patches[0]["features"])  # warm-up
    parity_rows = []
    for p in patches:
        pred = decode_full(model, p["features"])
        pred_np = quat_normalize(pred.detach().cpu().numpy().reshape(hr_h, hr_w, 4))
        saved = np.load(p["source_file_paths"]["sr_npy"])
        diff = symmetry_misorientation_degrees(pred_np, saved, ops)
        row = {"sample_id": p["sample_id"], "n_pixels": int(diff.size),
               "pixels_over_tol": int((diff > SAVED_TOL_DEG).sum()), **stats(diff, "diff_deg")}
        parity_rows.append(row)
        append_jsonl(out / "saved_output_parity.jsonl", row)
    parity_ok = all(r["pixels_over_tol"] == 0 for r in parity_rows)
    print(f"{key}: saved-output parity ok={parity_ok} max="
          f"{max(r['diff_deg_max'] for r in parity_rows):.3g} deg", flush=True)

    # Five decoder settings on full maps.
    conditions = condition_list(str(spec["crystal"]))
    preds: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    metric_rows, timing_rows, profile_rows = [], [], []
    for cond in conditions:
        rows = None
        if cond["fraction"] < 1.0:
            rows = rows_archive[f"{spec['crystal']}_{cond['row_count']}"]
        configure_dictionary(decoder, full_q, full_f, rows, int(cond["starts"]))
        _ = decode_full(model, patches[0]["features"])  # warm-up
        torch.cuda.synchronize()
        preds[cond["key"]] = {}
        for p in patches:
            pred, ms = timed_cuda_call(lambda f=p["features"]: decode_full(model, f))
            pred_np = quat_normalize(pred.detach().cpu().numpy().reshape(hr_h, hr_w, 4))
            ang = symmetry_misorientation_degrees(pred_np, p["hr"], ops).reshape(hr_h, hr_w)
            with torch.no_grad():
                res = torch.linalg.vector_norm(model.encode(pred.detach()) - p["features"], dim=-1)
            res = res.cpu().numpy().reshape(hr_h, hr_w)
            preds[cond["key"]][p["sample_id"]] = {"ang": ang, "res": res, "q": pred_np}
            timing_rows.append({"material": key, "condition": cond["key"], "sample_id": p["sample_id"],
                                "n_queries": hr_h * hr_w, "decoder_cuda_ms": ms})
            mrow = {"material": key, "condition": cond["key"], "starts": cond["starts"],
                    "density": cond["fraction"], "dictionary_rows": cond["row_count"],
                    "sample_id": p["sample_id"], **stats(ang, "err_all_deg"),
                    **stats(ang[~retained], "err_nonretained_deg"), **stats(res, "feat_residual")}
            metric_rows.append(mrow)
            append_jsonl(out / "metric_rows.jsonl", mrow)
        # Stage profile on the full sample-0 map (instrumented copy, parity-checked).
        ref = decode_full(model, patches[0]["features"])
        orig_ns = install_profiled_seed_search(decoder)
        orig_fw = install_profiled_decoder_forward(decoder)
        try:
            inst = decode_full(model, patches[0]["features"])
            par = symmetry_misorientation_degrees(ref.detach().cpu().numpy(), inst.detach().cpu().numpy(), ops)
            prof = stage_profile(model, [patches[0]["features"]], cond)
            prof.update({"material": key, "scope": "full_patch_sample_0",
                         "instrumented_vs_plain_max_deg": float(par.max())})
            profile_rows.append(prof)
        finally:
            decoder._nearest_seed_indices = orig_ns
            decoder.forward = orig_fw
        print(f"{key}: {cond['key']} done at {time.monotonic() - t0:.0f}s; mean err "
              f"{np.mean([r['err_all_deg_mean'] for r in metric_rows if r['condition'] == cond['key']]):.4f} deg",
              flush=True)

    # Paired differences against K2_full (per patch, all pixels).
    for r in metric_rows:
        a = preds[r["condition"]][r["sample_id"]]
        b = preds["K2_full"][r["sample_id"]]
        r.update(stats(a["ang"] - b["ang"], "paired_err_delta_deg"))
        flip = symmetry_misorientation_degrees(a["q"], b["q"], ops)
        r["frac_pixels_changed_gt_0p5deg_vs_K2full"] = float((flip > 0.5).mean())
        r["frac_pixels_changed_gt_5deg_vs_K2full"] = float((flip > 5.0).mean())

    # Batch-composition sensitivity: decode the 1,024 sampled sites alone.
    configure_dictionary(decoder, full_q, full_f, None, 2)
    batch_rows = []
    for p in patches:
        q_sites = decode_full(model, p["features_sites"]).detach().cpu().numpy()
        full_sites = preds["K2_full"][p["sample_id"]]["q"][p["sites"][:, 0], p["sites"][:, 1]]
        d = symmetry_misorientation_degrees(quat_normalize(q_sites), full_sites, ops)
        batch_rows.append({"sample_id": p["sample_id"], "n_sites": int(d.size),
                           "sites_over_0p02deg": int((d > 0.02).sum()), **stats(d, "diff_deg")})

    # Encoder, feature backbone and end-to-end timing (all 10 patches x 3 repeats for
    # encoder/backbone; sample-0 full forward_sr warm-up + 3 repeats).
    enc_rows = []
    for rep in range(3):
        for p in patches:
            q_flat, lr_shape = _flatten_quat_chw(p["lr_tensor"])
            with torch.no_grad():
                feat_lr, enc_ms = timed_cuda_call(lambda q=q_flat: model.encode(q))
                _, bb_ms = timed_cuda_call(lambda q=q_flat, f=feat_lr, s=lr_shape: model._forward_sr_features(
                    lr_quats=q, feat_lr=f, lr_shape=s, return_aux=False))
            enc_rows.append({"sample_id": p["sample_id"], "repeat": rep + 1,
                             "encoder_cuda_ms": enc_ms, "backbone_cuda_ms": bb_ms})
    q_flat, lr_shape = _flatten_quat_chw(patches[0]["lr_tensor"])

    def e2e():
        with torch.no_grad():
            with torch.enable_grad():
                return model.forward_sr(q_flat, lr_shape=lr_shape, normalize_input=True)

    e2e()
    e2e_rows = []
    for rep in range(3):
        _, cuda_ms, wall_ms = timed_cuda_and_wall_call(e2e)
        e2e_rows.append({"repeat": rep + 1, "cuda_ms": cuda_ms, "wall_ms": wall_ms})

    prod_hash_after = {p.name: sha256(p) for p in (prod_q, prod_feat, prod_meta)}
    assert prod_hash_after == prod_hash_before, "production cache changed"

    write_csv(out / "per_patch_metrics.csv", metric_rows)
    write_csv(out / "decoder_timing.csv", timing_rows)
    write_csv(out / "stage_profile_full_sample0.csv", profile_rows)
    write_csv(out / "encoder_backbone_timing.csv", enc_rows)
    write_csv(out / "end_to_end_timing.csv", e2e_rows)
    write_csv(out / "batch_composition_sensitivity.csv", batch_rows)
    write_csv(out / "saved_output_parity.csv", parity_rows)

    # Condition-level summary (means across the ten patches).
    summary = {}
    for cond in conditions:
        rs = [r for r in metric_rows if r["condition"] == cond["key"]]
        ts = [r["decoder_cuda_ms"] for r in timing_rows if r["condition"] == cond["key"]]
        summary[cond["key"]] = {
            "starts": cond["starts"], "density": cond["fraction"], "rows": cond["row_count"],
            "err_all_deg_mean_over_patches": float(np.mean([r["err_all_deg_mean"] for r in rs])),
            "err_nonretained_deg_mean_over_patches": float(np.mean([r["err_nonretained_deg_mean"] for r in rs])),
            "paired_err_delta_deg_mean_over_patches": float(np.mean([r["paired_err_delta_deg_mean"] for r in rs])),
            "paired_err_delta_deg_min_patch": float(np.min([r["paired_err_delta_deg_mean"] for r in rs])),
            "paired_err_delta_deg_max_patch": float(np.max([r["paired_err_delta_deg_mean"] for r in rs])),
            "frac_pixels_changed_gt_0p5deg_mean": float(np.mean([r["frac_pixels_changed_gt_0p5deg_vs_K2full"] for r in rs])),
            "feat_residual_mean_over_patches": float(np.mean([r["feat_residual_mean"] for r in rs])),
            "decoder_cuda_ms_mean": float(np.mean(ts)),
            "decoder_cuda_ms_sd": float(np.std(ts, ddof=1)),
        }
    result = {
        "material": spec["name"], "key": key, "symmetry": spec["symmetry"],
        "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": sha256(checkpoint),
        "hr_shape": [hr_h, hr_w], "n_patches": len(patches),
        "decoder": {"steps": decoder.steps, "lr": decoder.lr, "production_starts": 2},
        "dictionary": dictionary,
        "saved_output_parity_all_pixels": {"tolerance_deg": SAVED_TOL_DEG, "passed": parity_ok,
                                           "max_deg": max(r["diff_deg_max"] for r in parity_rows)},
        "conditions": summary,
        "stage_profile_full_sample0": profile_rows,
        "encoder_cuda_ms_mean": float(np.mean([r["encoder_cuda_ms"] for r in enc_rows])),
        "backbone_cuda_ms_mean": float(np.mean([r["backbone_cuda_ms"] for r in enc_rows])),
        "end_to_end_sample0": e2e_rows,
        "batch_composition_sensitivity": {
            "max_deg": max(r["diff_deg_max"] for r in batch_rows),
            "sites_over_0p02deg": int(sum(r["sites_over_0p02deg"] for r in batch_rows)),
            "n_sites": int(sum(r["n_sites"] for r in batch_rows)),
        },
        "production_cache_unchanged": True,
        "elapsed_s": time.monotonic() - t0,
    }
    write_json(out / "result.json", result)
    del model, decoder
    torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "analysis/out/reviewer_decoder_diagnostics_fullmap_20261217")
    ap.add_argument("--temp-cache", type=Path, default=Path("/tmp/reviewer_decoder_fullmap_cache_20261217"))
    ap.add_argument("--materials", nargs="*", default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.temp_cache.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    identity = json.loads(RUNTIME_IDENTITY.read_text())
    with np.load(ROW_ARCHIVE) as z:
        rows_archive = {k: np.asarray(z[k]) for k in z.files}
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script_sha256": sha256(Path(__file__))}
    results = {"environment": env, "materials": {}}
    for spec in MATERIALS:
        if args.materials and spec["key"] not in args.materials:
            continue
        ident = next(v for v in identity["materials"].values() if v.get("crystal") == spec["crystal"])
        results["materials"][spec["key"]] = run_material(spec, args, ident, rows_archive, args.out_dir)
        write_json(args.out_dir / "summary.json", results)
    print(json.dumps(results, indent=1), flush=True)


if __name__ == "__main__":
    main()
