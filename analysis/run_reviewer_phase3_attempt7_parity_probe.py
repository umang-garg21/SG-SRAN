#!/usr/bin/env python3
"""Compare full-map and query-only decoding for the saved FCC parity gate."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch as mock_patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import conjugated_ops, misorientation_fast  # noqa: E402
from analysis.check_reviewer_phase3_gpu_idle import check_gpu_idle  # noqa: E402
from analysis.prepare_cubochoric_stratified_dictionaries import sha256  # noqa: E402
from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS,
    decode_once,
    load_fixed_test_patches,
    quat_normalize,
)
from analysis.verify_reviewer_phase3a_clearance import (  # noqa: E402
    verify_clearance,
    verify_plan_revision,
)
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw  # noqa: E402
from models.SR_4x4_from_4x1_ocrp_anchorless import (  # noqa: E402
    CubochoricOptimizingLocalIsoDecoder,
    _normalize_quaternions,
)
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

MAX_SECONDS = 400
PARITY_TOLERANCE_DEG = 0.02
EXPECTED_GPU_UUID = "GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"


def write_json(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "max_deg": float(np.max(values)),
        "mean_deg": float(np.mean(values)),
        "p95_deg": float(np.percentile(values, 95)),
    }


def assess_batching_attribution(
    query_only_vs_saved: np.ndarray,
    full_map_vs_saved: np.ndarray,
    *,
    parity_tolerance_deg: float = PARITY_TOLERANCE_DEG,
    prior_max_deg: float = 0.311533,
) -> dict[str, object]:
    query_only_vs_saved = np.asarray(query_only_vs_saved, dtype=np.float64)
    full_map_vs_saved = np.asarray(full_map_vs_saved, dtype=np.float64)
    if query_only_vs_saved.shape != full_map_vs_saved.shape or query_only_vs_saved.size == 0:
        raise ValueError("Per-site query-only and full-map error arrays must have the same nonzero shape")
    worst_index = int(np.argmax(query_only_vs_saved))
    query_error = float(query_only_vs_saved[worst_index])
    full_error = float(full_map_vs_saved[worst_index])
    all_full_sites_pass = float(np.max(full_map_vs_saved)) <= parity_tolerance_deg
    prior_max_reproduced = round(float(np.max(query_only_vs_saved)), 6) == prior_max_deg
    explained = (
        prior_max_reproduced
        and all_full_sites_pass
        and query_error > parity_tolerance_deg
        and full_error <= parity_tolerance_deg
    )
    return {
        "query_only_worst_index": worst_index,
        "query_only_worst_error_deg": query_error,
        "full_map_error_at_query_only_worst_site_deg": full_error,
        "full_map_all_sites_pass": all_full_sites_pass,
        "prior_query_only_max_reproduced_to_six_decimals": prior_max_reproduced,
        "specific_mismatch_explained_by_batching": explained,
    }


def load_verified_production_cache(
    decoder: CubochoricOptimizingLocalIsoDecoder,
    runtime_record: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    paths = decoder._cache_paths()
    if paths is None:
        raise AssertionError("The production decoder cache path is disabled")
    q_path, feature_path, metadata_path = paths
    expected_paths = (
        runtime_record.get("quaternion_path"),
        runtime_record.get("feature_path"),
        runtime_record.get("metadata_path"),
    )
    if tuple(str(path.resolve()) for path in paths) != tuple(
        str(Path(str(path)).resolve()) for path in expected_paths
    ):
        raise AssertionError("Decoder cache paths differ from the verified runtime identity")
    expected_metadata = runtime_record.get("expected_metadata")
    if decoder._cache_metadata() != expected_metadata:
        raise AssertionError("Decoder metadata changed after runtime identity verification")
    expected_hashes = (
        runtime_record.get("quaternion_sha256"),
        runtime_record.get("feature_sha256"),
        runtime_record.get("metadata_sha256"),
    )
    if tuple(sha256(path) for path in paths) != expected_hashes:
        raise AssertionError("Production decoder cache changed before read-only loading")
    if json.loads(metadata_path.read_text(encoding="utf-8")) != expected_metadata:
        raise AssertionError("Production decoder metadata file does not match the runtime identity")

    quats_np = np.load(q_path, allow_pickle=False)
    features_np = np.load(feature_path, allow_pickle=False)
    if (
        quats_np.ndim != 2
        or quats_np.shape[1] != 4
        or features_np.ndim != 2
        or features_np.shape[0] != quats_np.shape[0]
        or features_np.shape[1] != decoder.target_dim
    ):
        raise AssertionError("Production decoder cache arrays have unexpected dimensions")
    device = decoder.encoder.embedding.group_mats.device
    table_quats = torch.from_numpy(np.array(quats_np, dtype=np.float32, copy=True)).to(device)
    table_features = torch.from_numpy(np.array(features_np, dtype=np.float32, copy=True)).to(device)
    return _normalize_quaternions(table_quats), table_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse a non-empty parity-probe directory: {out_dir}")
    run_state_path = out_dir / "run_state.json"
    run_state: dict[str, object] = {
        "phase": 3,
        "probe": "fcc_full_map_vs_query_only_saved_output_parity",
        "status": "running",
        "gpu_index": args.gpu,
    }
    with run_state_path.open("x", encoding="utf-8") as handle:
        json.dump(run_state, handle, indent=2, sort_keys=True)
        handle.write("\n")

    start = time.monotonic()
    plan = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    run_state.update({"plan_revision": plan["revision"], "plan_sha256": plan["sha256"]})
    write_json(run_state_path, run_state)
    phase3a_dir = ROOT / "analysis/out/reviewer_phase3"
    identity_path = phase3a_dir / "runtime_dictionary_identity_cuda1_20261216_attempt5.json"
    archive_path = phase3a_dir / "cubochoric_stratified_row_indices_20261216_attempt5.npz"
    row_manifest_path = phase3a_dir / "cubochoric_stratified_row_indices_20261216_attempt5.json"
    phase3a_receipt_path = phase3a_dir / "runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
    phase3a_review_path = ROOT / "Paper/reviews/phase3/completion_review_03a_attempt5.md"
    clearance = verify_clearance(
        identity_path,
        archive_path,
        row_manifest_path,
        phase3a_receipt_path,
        phase3a_review_path,
    )

    attempt6_state_path = phase3a_dir / "decoder_diagnostics_20261216_attempt6/run_state.json"
    attempt6_state = json.loads(attempt6_state_path.read_text(encoding="utf-8"))
    if attempt6_state.get("status") != "failed" or attempt6_state.get("materials", {}).get("fcc_in718", {}).get("completed_conditions") != []:
        raise AssertionError("Attempt 6 must remain stopped before any completed decoder condition")

    random.seed(42)
    np.random.seed(42)
    gpu_status = check_gpu_idle(
        args.gpu,
        EXPECTED_GPU_UUID,
        respect_visible_devices=True,
    )
    if args.gpu != 0:
        raise AssertionError("The probe must see only the selected physical GPU as logical cuda:0")
    torch.random.default_generator.manual_seed(42)
    torch.cuda.set_device(args.gpu)
    torch.cuda.manual_seed(42)
    device = torch.device(f"cuda:{args.gpu}")
    runtime_identity = json.loads(identity_path.read_text(encoding="utf-8"))
    runtime_record = next(
        value
        for value in runtime_identity["materials"].values()
        if value.get("material_key") == "fcc_in718"
    )
    spec = MATERIALS[0]
    model, _cfg, checkpoint, patches = load_fixed_test_patches(
        spec,
        device,
        runtime_record,
        sample_ids=(0,),
    )
    patch = patches[0]
    if patch["sample_id"] != 0:
        raise AssertionError("Parity probe did not load fixed FCC sample 0")
    if tuple(patch["hr"].shape[:2]) != (256, 256):
        raise AssertionError(f"Expected the frozen 256x256 FCC patch, got {patch['hr'].shape[:2]}")
    with mock_patch.object(
        CubochoricOptimizingLocalIsoDecoder,
        "_try_load_cached_table",
        lambda decoder: load_verified_production_cache(decoder, runtime_record),
    ):
        model.decoder = model._build_decoder()
    if model.decoder.num_starts != 2 or model.decoder.steps != 60:
        raise AssertionError("Parity probe decoder settings differ from the frozen production configuration")

    q_flat, lr_shape = _flatten_quat_chw(patch["lr_tensor"])
    flat_sites = patch["sites"][:, 0] * patch["hr"].shape[1] + patch["sites"][:, 1]
    flat_site_tensor = torch.as_tensor(flat_sites, dtype=torch.long, device=patch["features"].device)
    full_features = patch["features"]
    query_features = full_features[flat_site_tensor]
    if not torch.equal(query_features, patch["features_sites"]):
        raise AssertionError("Selected query features differ from the corresponding full-map feature rows")

    torch.cuda.synchronize()
    full_start = time.perf_counter()
    with torch.enable_grad():
        full_prediction = decode_once(model, full_features)
    torch.cuda.synchronize()
    full_elapsed = time.perf_counter() - full_start
    if time.monotonic() - start > MAX_SECONDS:
        raise TimeoutError("Parity probe exceeded its 400-second internal limit after full-map decoding")

    sampled_start = time.perf_counter()
    with torch.enable_grad():
        sampled_prediction = decode_once(model, query_features)
    torch.cuda.synchronize()
    sampled_elapsed = time.perf_counter() - sampled_start

    sites = patch["sites"]
    full_np = quat_normalize(full_prediction.detach().cpu().numpy().reshape(*patch["hr"].shape))
    sampled_np = quat_normalize(sampled_prediction.detach().cpu().numpy().reshape(-1, 4))
    full_sites = full_np[sites[:, 0], sites[:, 1]]
    saved_sites = quat_normalize(patch["saved_sr_sites"])
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))
    full_vs_saved = np.asarray(misorientation_fast(full_sites, saved_sites, ops), dtype=np.float32)
    sampled_vs_full = np.asarray(misorientation_fast(sampled_np, full_sites, ops), dtype=np.float32)
    sampled_vs_saved = np.asarray(misorientation_fast(sampled_np, saved_sites, ops), dtype=np.float32)
    attribution = assess_batching_attribution(sampled_vs_saved, full_vs_saved)
    query_only_worst_index = int(attribution["query_only_worst_index"])
    query_only_worst_site = [int(value) for value in sites[query_only_worst_index]]
    same_site_full_map_error = float(attribution["full_map_error_at_query_only_worst_site_deg"])
    prior_max_reproduced = bool(attribution["prior_query_only_max_reproduced_to_six_decimals"])
    specific_mismatch_explained = bool(attribution["specific_mismatch_explained_by_batching"])
    config_path = Path(str(spec["exp_dir"])) / "config_new.json"
    result = {
        "status": "completed_probe",
        "plan_revision": plan["revision"],
        "plan_sha256": plan["sha256"],
        "phase3a_clearance": clearance,
        "attempt6_run_state": str(attempt6_state_path.relative_to(ROOT)),
        "attempt6_run_state_sha256": sha256(attempt6_state_path),
        "material": "fcc_in718",
        "sample_id": 0,
        "sample_key": patch["sample_key"],
        "selected_site_count": int(len(sites)),
        "predecoder_features_shared": True,
        "query_feature_max_abs_difference_from_full_map_rows": float(
            torch.max(torch.abs(query_features - patch["features_sites"])).item()
        ),
        "site_seed": int(patch["site_seed"]),
        "full_map_site_count": int(patch["hr"].shape[0] * patch["hr"].shape[1]),
        "parity_tolerance_deg": PARITY_TOLERANCE_DEG,
        "full_map_vs_saved": summarize(full_vs_saved),
        "query_only_vs_full_map": summarize(sampled_vs_full),
        "query_only_vs_saved": summarize(sampled_vs_saved),
        "full_map_all_sites_pass": attribution["full_map_all_sites_pass"],
        "prior_attempt6_reported_max_deg": 0.311533,
        "query_only_max_reproduced_to_six_decimals": prior_max_reproduced,
        "query_only_worst_site_rc": query_only_worst_site,
        "query_only_worst_site_error_deg": float(sampled_vs_saved[query_only_worst_index]),
        "full_map_vs_saved_at_query_only_worst_site_deg": same_site_full_map_error,
        "specific_mismatch_explained_by_batching": specific_mismatch_explained,
        "site_rc": sites.astype(int).tolist(),
        "full_map_vs_saved_per_site_deg": full_vs_saved.astype(float).tolist(),
        "query_only_vs_full_map_per_site_deg": sampled_vs_full.astype(float).tolist(),
        "query_only_vs_saved_per_site_deg": sampled_vs_saved.astype(float).tolist(),
        "full_map_elapsed_seconds": full_elapsed,
        "query_only_elapsed_seconds": sampled_elapsed,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256(config_path),
        "saved_prediction_sha256": patch["source_file_sha256"]["sr_npy"],
        "source_file_sha256": patch["source_file_sha256"],
        "source_file_paths": patch["source_file_paths"],
        "runtime_dictionary_hashes": {
            key: runtime_record[key]
            for key in ("quaternion_sha256", "feature_sha256", "metadata_sha256")
        },
        "runtime_dictionary_paths": {
            key: runtime_record[key]
            for key in ("quaternion_path", "feature_path", "metadata_path")
        },
        "gpu_logical_index": args.gpu,
        "gpu_physical_index": 1,
        "gpu_name": torch.cuda.get_device_name(args.gpu),
        "gpu_idle_check": gpu_status,
        "elapsed_seconds": time.monotonic() - start,
    }
    if result["specific_mismatch_explained_by_batching"]:
        result["interpretation"] = "attempt6_max_reproduced; same_site_full_map_passes_and_query_only_fails"
    elif prior_max_reproduced:
        result["interpretation"] = "attempt6_max_reproduced_but_full_map_does_not_resolve_same_site_error"
    else:
        result["interpretation"] = "attempt6_max_not_reproduced; batching_cause_unproven"

    if result["elapsed_seconds"] > MAX_SECONDS:
        raise TimeoutError("Parity probe exceeded its 400-second internal limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    run_state.update(
        {
            "status": "completed_probe",
            "result_file": str(args.output.relative_to(ROOT)),
            "result_sha256": sha256(args.output),
            "interpretation": result["interpretation"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
    )
    write_json(run_state_path, run_state)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
