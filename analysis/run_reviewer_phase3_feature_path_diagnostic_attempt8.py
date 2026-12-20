#!/usr/bin/env python3
"""Compare attempt-7 and normal-inference feature paths on FCC sample 0."""

from __future__ import annotations

import argparse
import hashlib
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

from analysis.check_reviewer_phase3_gpu_idle import check_gpu_idle  # noqa: E402
from analysis.metric_panel_hardened import conjugated_ops, misorientation_fast  # noqa: E402
from analysis.prepare_cubochoric_stratified_dictionaries import sha256  # noqa: E402
from analysis.run_reviewer_phase3_attempt7_parity_probe import (  # noqa: E402
    EXPECTED_GPU_UUID,
    load_verified_production_cache,
)
from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS,
    decode_once,
    load_fixed_test_patches,
    quat_normalize,
)
from analysis.supervise_reviewer_phase3_parity_probe import (  # noqa: E402
    collect_probe_input_identity,
    validate_result_identity,
)
from analysis.verify_reviewer_phase3a_clearance import (  # noqa: E402
    verify_clearance,
    verify_plan_revision,
)
from inference.infer_iso_embedding_sr_attn import _flatten_quat_chw  # noqa: E402
from models.SR_4x4_from_4x1_ocrp_anchorless import (  # noqa: E402
    CubochoricOptimizingLocalIsoDecoder,
)
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

ATTEMPT7_RESULT = ROOT / "analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7/result.json"
ATTEMPT7_RECEIPT = ROOT / "analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7_receipt.json"
EXPECTED_ATTEMPT7_RESULT_SHA256 = "9cc78155dc6114879b817fc8717832d81127451f7136aaf7e83e564622d91302"
PARITY_TOLERANCE_DEG = 0.02
MAX_SECONDS = 150
DESIGN_REVIEW = ROOT / "Paper/reviews/phase3/design_review_feature_path_parity_diagnostic_attempt8_rev4.md"
SOURCE_FILES = (
    "Paper/reviewer_revision_plan.md",
    "Paper/reviews/phase3/feature_path_parity_diagnostic_attempt8_rev4.md",
    "Paper/reviews/phase3/design_review_feature_path_parity_diagnostic_attempt8_rev4.md",
    "analysis/run_reviewer_phase3_feature_path_diagnostic_attempt8.py",
    "analysis/run_reviewer_phase3_attempt7_parity_probe.py",
    "analysis/run_reviewer_phase3_decoder_diagnostics.py",
    "analysis/metric_panel_hardened.py",
    "analysis/supervise_reviewer_phase3_parity_probe.py",
    "analysis/check_reviewer_phase3_gpu_idle.py",
    "analysis/prepare_cubochoric_stratified_dictionaries.py",
    "analysis/verify_reviewer_phase3a_clearance.py",
    "inference/infer_iso_embedding_sr_attn.py",
    "models/SR_4x4_from_4x1_ocrp_anchorless.py",
    "models/local_iso_embedding.py",
    "training/config_utils.py",
    "training/quaternion_dataset.py",
    "utils/symmetry_utils.py",
    "scripts/launch_reviewer_phase3_feature_path_diagnostic_attempt8_tmux.sh",
    "scripts/run_reviewer_phase3_feature_path_diagnostic_attempt8_tmux.sh",
    "tests/test_reviewer_phase3_feature_path_diagnostic.py",
)


def source_identity() -> dict[str, str]:
    return {name: sha256(ROOT / name) for name in SOURCE_FILES}


def verify_design_review(path: Path = DESIGN_REVIEW) -> str:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    verdict_lines = [line for line in lines if "Verdict:" in line]
    if lines.count("Verdict: PASS") != 1 or verdict_lines != ["Verdict: PASS"]:
        raise RuntimeError("Independent design review must contain exactly one standalone Verdict: PASS")
    return sha256(path)


def tensor_sha256(tensor: torch.Tensor) -> str:
    values = tensor.detach().to(torch.float32).cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def flatten_raw_inference_input(lr_array: np.ndarray, device: torch.device) -> tuple[torch.Tensor, tuple[int, int]]:
    raw_lr = torch.from_numpy(np.array(lr_array, copy=True)).to(device=device, dtype=torch.float32)
    return _flatten_quat_chw(raw_lr)


def reset_rng(seed: int, gpu: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.set_device(gpu)
    torch.cuda.manual_seed(seed)


def select_outlier_sites(result: dict[str, object]) -> list[list[int]]:
    sites = np.asarray(result["site_rc"], dtype=np.int64)
    errors = np.asarray(result["full_map_vs_saved_per_site_deg"], dtype=np.float64)
    tolerance = float(result["parity_tolerance_deg"])
    if sites.shape != (1024, 2) or errors.shape != (1024,):
        raise AssertionError("Attempt-7 baseline must contain the frozen 1,024 sites")
    return sites[errors > tolerance].astype(int).tolist()


def checked_flat_site_indices(
    pinned_sites: np.ndarray,
    loaded_sites: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    pinned = np.asarray(pinned_sites, dtype=np.int64)
    loaded = np.asarray(loaded_sites, dtype=np.int64)
    if pinned.ndim != 2 or pinned.shape[1:] != (2,) or pinned.shape[0] == 0 or not np.array_equal(pinned, loaded):
        raise AssertionError("Pinned sites differ from the fixed-test loader coordinates")
    if np.any(pinned < 0) or np.any(pinned[:, 0] >= height) or np.any(pinned[:, 1] >= width):
        raise AssertionError("A selected site falls outside the HR map")
    flat = pinned[:, 0] * width + pinned[:, 1]
    if np.unique(flat).size != flat.size:
        raise AssertionError("Selected sites are not unique")
    return flat


def selected_feature_rows(
    features: torch.Tensor,
    sites: np.ndarray,
    flat_indices: np.ndarray,
    height: int,
    width: int,
) -> torch.Tensor:
    if features.ndim != 2 or features.shape[0] != height * width:
        raise AssertionError("Feature rows do not match the row-major HR map size")
    rc = torch.as_tensor(sites, dtype=torch.long, device=features.device)
    flat = torch.as_tensor(flat_indices, dtype=torch.long, device=features.device)
    by_coordinates = features.reshape(height, width, -1)[rc[:, 0], rc[:, 1]]
    by_flat_index = features.index_select(0, flat)
    if not torch.equal(by_coordinates, by_flat_index):
        raise AssertionError("HR coordinates do not map to the expected row-major feature rows")
    return by_flat_index


def interpret_feature_and_query_results(
    full_map_vs_saved_deg: np.ndarray,
    query_vs_full_deg: np.ndarray,
    tolerance_deg: float = PARITY_TOLERANCE_DEG,
) -> dict[str, bool]:
    full_errors = np.asarray(full_map_vs_saved_deg, dtype=np.float64)
    query_errors = np.asarray(query_vs_full_deg, dtype=np.float64)
    if full_errors.shape != (1024,) or query_errors.shape != (1024,):
        raise ValueError("Expected 1,024 selected-site errors")
    full_pass = bool(np.all(full_errors <= tolerance_deg))
    return {
        "full_map_all_sites_pass": full_pass,
        "selected_query_batching_effect_supported": bool(
            full_pass and np.any(query_errors > tolerance_deg)
        ),
    }


def site_feature_differences(
    probe_features: torch.Tensor,
    inference_features: torch.Tensor,
    flat_sites: torch.Tensor,
) -> tuple[float, float, np.ndarray]:
    if probe_features.shape != inference_features.shape:
        raise AssertionError("Attempt-7 and inference-path feature maps have different shapes")
    diff = (probe_features - inference_features).abs()
    row_max = diff.max(dim=-1).values
    selected_max = row_max[flat_sites]
    return (
        float(diff.max().item()),
        float(torch.mean(diff.square()).sqrt().item()),
        selected_max.detach().cpu().numpy().astype(np.float64),
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    design_review_sha256 = verify_design_review(DESIGN_REVIEW)
    started = time.monotonic()
    plan = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    if plan["revision"] != "2.17":
        raise AssertionError(f"Expected reviewer plan 2.17, found {plan['revision']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_state_path = args.output.parent / "run_state.json"
    run_state = {
        "phase": 3,
        "probe": "feature_path_parity_diagnostic_attempt8",
        "status": "running",
        "gpu_index": args.gpu,
        "plan_revision": plan["revision"],
        "plan_sha256": plan["sha256"],
    }
    with run_state_path.open("x", encoding="utf-8") as handle:
        json.dump(run_state, handle, indent=2, sort_keys=True)
        handle.write("\n")

    phase3a_dir = ROOT / "analysis/out/reviewer_phase3"
    clearance = verify_clearance(
        phase3a_dir / "runtime_dictionary_identity_cuda1_20261216_attempt5.json",
        phase3a_dir / "cubochoric_stratified_row_indices_20261216_attempt5.npz",
        phase3a_dir / "cubochoric_stratified_row_indices_20261216_attempt5.json",
        phase3a_dir / "runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json",
        ROOT / "Paper/reviews/phase3/completion_review_03a_attempt5.md",
    )

    baseline_digest = sha256(ATTEMPT7_RESULT)
    if baseline_digest != EXPECTED_ATTEMPT7_RESULT_SHA256:
        raise AssertionError("Attempt-7 result changed since the reviewed baseline")
    baseline_receipt = json.loads(ATTEMPT7_RECEIPT.read_text(encoding="utf-8"))
    baseline = json.loads(ATTEMPT7_RESULT.read_text(encoding="utf-8"))
    baseline_run_state_path = ATTEMPT7_RESULT.parent / "run_state.json"
    baseline_run_state = json.loads(baseline_run_state_path.read_text(encoding="utf-8"))
    if baseline_run_state.get("status") != "completed_probe":
        raise AssertionError("Attempt-7 baseline did not complete")
    if baseline_run_state.get("result_sha256") != baseline_digest or baseline_receipt.get("hash_errors"):
        raise AssertionError("Attempt-7 result, run-state hash or receipt is inconsistent")
    if (
        baseline_receipt.get("runner_exit_status") != 0
        or baseline_receipt.get("runner_process_reaped") is not True
        or baseline_receipt.get("runner_term_sent") is not False
        or baseline_receipt.get("runner_kill_sent") is not False
        or baseline_receipt.get("run_state_update_status") != "checked"
        or baseline_receipt.get("input_and_output_sha256", {}).get("result") != baseline_digest
        or baseline_receipt.get("session_elapsed_seconds_at_receipt", float("inf")) > 480
    ):
        raise AssertionError("Attempt-7 receipt does not certify a clean, on-time run")
    baseline_identity_errors = validate_result_identity(
        ATTEMPT7_RESULT,
        baseline_receipt["probe_input_identity"],
    )
    if baseline_identity_errors:
        raise AssertionError(f"Attempt-7 result identity is invalid: {baseline_identity_errors}")
    outlier_sites = select_outlier_sites(baseline)
    if len(outlier_sites) != 9:
        raise AssertionError(f"Expected the nine frozen full-map outliers, found {len(outlier_sites)}")

    probe_identity, probe_identity_errors = collect_probe_input_identity()
    if probe_identity_errors:
        raise AssertionError(f"Current sample/checkpoint inputs failed identity checks: {probe_identity_errors}")
    probe_sources_before = source_identity()

    gpu_status = check_gpu_idle(args.gpu, EXPECTED_GPU_UUID, respect_visible_devices=True)
    if args.gpu != 0:
        raise AssertionError("The runner must see only the selected physical GPU as logical cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    runtime_identity_path = phase3a_dir / "runtime_dictionary_identity_cuda1_20261216_attempt5.json"
    runtime_identity = json.loads(runtime_identity_path.read_text(encoding="utf-8"))
    runtime_record = next(
        row for row in runtime_identity["materials"].values() if row.get("material_key") == "fcc_in718"
    )
    model, _cfg, checkpoint, patches = load_fixed_test_patches(
        MATERIALS[0], device, runtime_record, sample_ids=(0,)
    )
    patch = patches[0]
    if int(patch["sample_id"]) != 0 or tuple(patch["hr"].shape[:2]) != (256, 256):
        raise AssertionError("Unexpected FCC sample or HR shape")
    sites = np.asarray(baseline["site_rc"], dtype=np.int64)
    hr_height, hr_width = patch["hr"].shape[:2]
    flat_sites = checked_flat_site_indices(sites, patch["sites"], hr_height, hr_width)
    flat_site_tensor = torch.as_tensor(flat_sites, dtype=torch.long, device=device)

    with mock_patch.object(
        CubochoricOptimizingLocalIsoDecoder,
        "_try_load_cached_table",
        lambda decoder: load_verified_production_cache(decoder, runtime_record),
    ):
        model.decoder = model._build_decoder()
    if model.decoder.num_starts != 2 or model.decoder.steps != 60:
        raise AssertionError("Loaded decoder settings differ from the attempt-7 production configuration")

    if not np.array_equal(patch["lr"], np.load(patch["source_file_paths"]["lr_npy"], allow_pickle=False)):
        raise AssertionError("Saved LR input differs from the fixed-test loader array")
    q_flat, lr_shape = flatten_raw_inference_input(patch["lr"], device)
    if lr_shape != (hr_height // 4, hr_width // 4) or tuple(q_flat.shape) != (
        lr_shape[0] * lr_shape[1],
        4,
    ):
        raise AssertionError("Raw saved LR input has an unexpected 4x4-to-1x4 spatial shape")
    with torch.no_grad():
        probe_lr_flat, probe_lr_shape = _flatten_quat_chw(patch["lr_tensor"])
        probe_encoded = model.encode(probe_lr_flat)
        recomputed_probe_features, probe_hr_shape = model._forward_sr_features(
            lr_quats=probe_lr_flat,
            feat_lr=probe_encoded,
            lr_shape=probe_lr_shape,
            return_aux=False,
        )
    probe_features = patch["features"].detach().to(torch.float32)
    if (
        tuple(probe_hr_shape) != (hr_height, hr_width)
        or probe_lr_shape != lr_shape
        or not torch.equal(recomputed_probe_features.to(torch.float32), probe_features)
    ):
        raise AssertionError("Recomputed attempt-7 no-grad feature path is not an exact match")
    captured_features: list[torch.Tensor] = []
    hook = model.decoder.register_forward_pre_hook(
        lambda _module, inputs: captured_features.append(inputs[0].detach().clone())
    )
    try:
        reset_rng(42, args.gpu)
        torch.cuda.synchronize()
        forward_start = time.perf_counter()
        with torch.no_grad():
            with torch.enable_grad():
                inference_prediction = model.forward_sr(q_flat, lr_shape, normalize_input=True)
        torch.cuda.synchronize()
        forward_elapsed = time.perf_counter() - forward_start
    finally:
        hook.remove()
    if len(captured_features) != 1:
        raise AssertionError(f"Expected one predecoder capture, found {len(captured_features)}")
    inference_features = captured_features[0]
    if inference_features.shape != probe_features.shape:
        raise AssertionError("Captured inference features differ in shape from attempt-7 features")
    if time.monotonic() - started > MAX_SECONDS:
        raise TimeoutError("Diagnostic exceeded its 150-second runtime cap after full inference")

    reset_rng(42, args.gpu)
    torch.cuda.synchronize()
    control_start = time.perf_counter()
    with torch.no_grad():
        with torch.enable_grad():
            uninstrumented_prediction = model.forward_sr(q_flat, lr_shape, normalize_input=True)
    torch.cuda.synchronize()
    control_elapsed = time.perf_counter() - control_start

    query_features = selected_feature_rows(
        inference_features, sites, flat_sites, hr_height, hr_width
    )
    reset_rng(42, args.gpu)
    torch.cuda.synchronize()
    query_start = time.perf_counter()
    query_prediction = decode_once(model, query_features)
    torch.cuda.synchronize()
    query_elapsed = time.perf_counter() - query_start
    if time.monotonic() - started > MAX_SECONDS:
        raise TimeoutError("Diagnostic exceeded its 150-second runtime cap")

    hr_shape = (hr_height, hr_width)
    inference_np = quat_normalize(inference_prediction.detach().cpu().numpy().reshape(*hr_shape, 4))
    control_np = quat_normalize(uninstrumented_prediction.detach().cpu().numpy().reshape(*hr_shape, 4))
    query_np = quat_normalize(query_prediction.detach().cpu().numpy().reshape(-1, 4))
    saved_np = quat_normalize(patch["saved_sr_sites"])
    full_selected = inference_np[sites[:, 0], sites[:, 1]]
    control_selected = control_np[sites[:, 0], sites[:, 1]]
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))

    full_vs_saved = np.asarray(misorientation_fast(full_selected, saved_np, ops), dtype=np.float64)
    control_vs_full = np.asarray(misorientation_fast(control_selected, full_selected, ops), dtype=np.float64)
    query_vs_saved = np.asarray(misorientation_fast(query_np, saved_np, ops), dtype=np.float64)
    query_vs_full = np.asarray(misorientation_fast(query_np, full_selected, ops), dtype=np.float64)

    feature_max, feature_rms, selected_feature_max = site_feature_differences(
        probe_features, inference_features, flat_site_tensor
    )
    hook_control_pass = bool(np.max(control_vs_full) <= PARITY_TOLERANCE_DEG)
    if not hook_control_pass:
        raise AssertionError("Hook control exceeds the saved-output angular tolerance")
    rows = {
        tuple(int(x) for x in rc): int(i)
        for i, rc in enumerate(sites.tolist())
    }
    outlier_records = []
    for rc in outlier_sites:
        i = rows[tuple(rc)]
        outlier_records.append(
            {
                "site_rc": rc,
                "attempt7_full_map_vs_saved_deg": float(baseline["full_map_vs_saved_per_site_deg"][i]),
                "probe_vs_inference_feature_max_abs": float(selected_feature_max[i]),
            }
        )
    query_worst = [int(x) for x in baseline["query_only_worst_site_rc"]]
    query_worst_index = rows[tuple(query_worst)]
    selected_site_metrics = [
        {
            "site_rc": [int(sites[i, 0]), int(sites[i, 1])],
            "attempt7_full_map_vs_saved_deg": float(baseline["full_map_vs_saved_per_site_deg"][i]),
            "probe_vs_inference_feature_max_abs": float(selected_feature_max[i]),
            "inference_forward_vs_saved_deg": float(full_vs_saved[i]),
            "query_from_inference_features_vs_saved_deg": float(query_vs_saved[i]),
            "query_from_inference_features_vs_forward_full_deg": float(query_vs_full[i]),
        }
        for i in range(len(sites))
    ]
    for row in outlier_records:
        i = rows[tuple(row["site_rc"])]
        row["inference_forward_vs_saved_deg"] = float(full_vs_saved[i])
        row["query_from_inference_features_vs_saved_deg"] = float(query_vs_saved[i])
        row["query_from_inference_features_vs_full_deg"] = float(query_vs_full[i])
    branches = interpret_feature_and_query_results(
        full_vs_saved,
        query_vs_full,
    )

    source_hashes_after = source_identity()
    changed_sources = {
        name: {"before": probe_sources_before[name], "after": source_hashes_after[name]}
        for name in probe_sources_before
        if probe_sources_before[name] != source_hashes_after[name]
    }
    if changed_sources:
        raise AssertionError(f"Diagnostic sources changed during the run: {changed_sources}")

    config_path = Path(str(MATERIALS[0]["exp_dir"])) / "config_new.json"
    result = {
        "status": "completed_feature_path_diagnostic",
        "plan_revision": plan["revision"],
        "plan_sha256": plan["sha256"],
        "phase3a_clearance": clearance,
        "design_review_sha256": design_review_sha256,
        "probe_input_identity": {
            key: probe_identity[key]
            for key in (
                "config",
                "checkpoint",
                "lr_input",
                "hr_input",
                "saved_prediction",
                "dictionary_quaternions",
                "dictionary_features",
                "dictionary_metadata",
            )
        },
        "material": "fcc_in718",
        "sample_id": 0,
        "hr_shape": list(hr_shape),
        "selected_site_count": int(len(sites)),
        "selected_site_rc": sites.tolist(),
        "selected_site_metrics": selected_site_metrics,
        "attempt7_result_path": str(ATTEMPT7_RESULT.relative_to(ROOT)),
        "attempt7_result_sha256": baseline_digest,
        "attempt7_outlier_site_count": len(outlier_sites),
        "attempt7_outlier_sites": outlier_records,
        "attempt7_query_worst_site": query_worst,
        "attempt7_query_worst_full_map_vs_saved_deg": float(
            baseline["full_map_vs_saved_per_site_deg"][query_worst_index]
        ),
        "probe_feature_sha256": tensor_sha256(probe_features),
        "probe_feature_path_recomputed_exactly": True,
        "probe_feature_path": "load_fixed_test_patches shared with attempt 7; encode and _forward_sr_features under torch.no_grad",
        "inference_lr_input": "original saved LR array; forward_sr(normalize_input=True) performs production normalization once",
        "inference_feature_sha256": tensor_sha256(inference_features),
        "probe_vs_inference_feature_max_abs": feature_max,
        "probe_vs_inference_feature_rms": feature_rms,
        "probe_vs_inference_feature_max_abs_by_selected_site": selected_feature_max.tolist(),
        "inference_forward_hook_capture_count": len(captured_features),
        "hook_control_pass": hook_control_pass,
        "hook_control_forward_max_quaternion_abs": float(
            torch.max(torch.abs(inference_prediction.detach() - uninstrumented_prediction.detach())).item()
        ),
        "hook_control_forward_vs_full_selected_max_deg": float(control_vs_full.max()),
        "forward_sr_full_vs_saved": {
            "max_deg": float(full_vs_saved.max()),
            "mean_deg": float(full_vs_saved.mean()),
            "sites_over_tolerance": int(np.count_nonzero(full_vs_saved > PARITY_TOLERANCE_DEG)),
            "all_sites_pass": bool(np.max(full_vs_saved) <= PARITY_TOLERANCE_DEG),
        },
        "query_from_inference_features_vs_saved": {
            "max_deg": float(query_vs_saved.max()),
            "mean_deg": float(query_vs_saved.mean()),
            "sites_over_tolerance": int(np.count_nonzero(query_vs_saved > PARITY_TOLERANCE_DEG)),
            "all_sites_pass": bool(np.max(query_vs_saved) <= PARITY_TOLERANCE_DEG),
        },
        "query_from_inference_features_vs_forward_full": {
            "max_deg": float(query_vs_full.max()),
            "mean_deg": float(query_vs_full.mean()),
            "sites_over_tolerance": int(np.count_nonzero(query_vs_full > PARITY_TOLERANCE_DEG)),
        },
        "parity_tolerance_deg": PARITY_TOLERANCE_DEG,
        **branches,
        "full_map_elapsed_seconds": forward_elapsed,
        "hook_control_forward_elapsed_seconds": control_elapsed,
        "query_decode_elapsed_seconds": query_elapsed,
        "source_sha256": source_hashes_after,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": runtime_record["checkpoint_sha256"],
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": runtime_record["config_sha256"],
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
        "runtime_dictionary_cache_load": "verified production cache loaded through the attempt-7 fail-closed loader",
        "gpu_logical_index": args.gpu,
        "gpu_physical_index": 1,
        "gpu_name": torch.cuda.get_device_name(args.gpu),
        "gpu_idle_check": gpu_status,
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    run_state.update(
        {
            "status": "completed_probe",
            "result_sha256": sha256(args.output),
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    state_temp = run_state_path.with_suffix(".json.tmp")
    with state_temp.open("x", encoding="utf-8") as handle:
        json.dump(run_state, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    state_temp.replace(run_state_path)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    run(args)


if __name__ == "__main__":
    main()
