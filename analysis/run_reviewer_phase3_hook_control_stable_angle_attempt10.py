#!/usr/bin/env python3
"""Repeat the hooked/unhooked control with a stable quaternion-angle metric."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.prepare_cubochoric_stratified_dictionaries import sha256  # noqa: E402
from analysis.run_reviewer_phase3_attempt7_parity_probe import (  # noqa: E402
    EXPECTED_GPU_UUID,
    load_verified_production_cache,
)
from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS,
    load_fixed_test_patches,
    quat_normalize,
)
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees  # noqa: E402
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
ATTEMPT8_RESULT = ROOT / "analysis/out/reviewer_phase3/feature_path_parity_diagnostic_20261216_attempt8/result.json"
ATTEMPT8_RECEIPT = ROOT / "analysis/out/reviewer_phase3/feature_path_parity_diagnostic_20261216_attempt8_receipt.json"
ATTEMPT9_RESULT = ROOT / "analysis/out/reviewer_phase3/hook_control_telemetry_20261216_attempt9/result.json"
ATTEMPT9_RECEIPT = ROOT / "analysis/out/reviewer_phase3/hook_control_telemetry_20261216_attempt9_receipt.json"
ATTEMPT9_STATE = ATTEMPT9_RESULT.parent / "run_state.json"
ATTEMPT9_COMPLETION_REVIEW = ROOT / "Paper/reviews/phase3/completion_review_hook_control_telemetry_attempt9.md"
EXPECTED_ATTEMPT7_RESULT_SHA256 = "9cc78155dc6114879b817fc8717832d81127451f7136aaf7e83e564622d91302"
EXPECTED_ATTEMPT9_STATE_SHA256 = "df53b9488c08f72c1a5a8fd84f83890faa193a936cf7458daa42cdf16aaf754a"
EXPECTED_ATTEMPT9_RECEIPT_SHA256 = "ce278fae0c80d32b9218c0919e396de8064c350f2caaf84f4854f5b117fcbae0"
EXPECTED_ATTEMPT10_DESIGN_SHA256 = "c1738db9163129cc78a5a4b5a2f485c356d82e711a10db1758514e831870f87f"
EXPECTED_ATTEMPT10_DESIGN_REVIEW_SHA256 = "49576b4e13c84caebdb60a142f727bb8b52fac7272881e985dca5fc32b85e94c"
EXPECTED_ATTEMPT9_COMPLETION_REVIEW_SHA256 = "cbc6a47bb04aaae5af30c1755c615162de4bc269f472e15e83f4f544434ac872"
TOLERANCE_DEG = 0.02
ATTEMPT8_SOURCE_ALLOWED_UPDATES = {
    "Paper/reviewer_revision_plan.md": "Revision 2.18 corrects current phase/budget status only; scientific scope and criteria are unchanged.",
    "analysis/verify_reviewer_phase3a_clearance.py": "Accepts the verified Phase 3A artifacts against their immutable revision-2.17 plan snapshot.",
}
DESIGN_REVIEW = ROOT / "Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev2_independent_review.md"
SOURCE_FILES = (
    "Paper/reviewer_revision_plan.md",
    "Paper/reviews/phase3/hook_control_telemetry_attempt9_rev4.md",
    "Paper/reviews/phase3/design_review_hook_control_telemetry_attempt9_rev4.md",
    "Paper/reviews/phase3/hook_control_stable_angle_attempt10_design_rev2.md",
    "Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev2_independent_review.md",
    "Paper/reviews/phase3/hook_control_stable_angle_attempt10_design_rev1.md",
    "Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev1_independent_review.md",
    "Paper/reviews/phase3/completion_review_hook_control_telemetry_attempt9.md",
    "Paper/reviews/phase3/reviewer_revision_plan_rev2.17.md",
    "Paper/reviews/phase3/parity_probe_design_attempt7_rev7.md",
    "analysis/run_reviewer_phase3_hook_control_telemetry_attempt9.py",
    "analysis/run_reviewer_phase3_hook_control_stable_angle_attempt10.py",
    "analysis/reviewer_phase3_stable_angle.py",
    "analysis/run_reviewer_phase3_attempt7_parity_probe.py",
    "analysis/run_reviewer_phase3_feature_path_diagnostic_attempt8.py",
    "analysis/run_reviewer_phase3_decoder_diagnostics.py",
    "analysis/supervise_reviewer_phase3_parity_probe.py",
    "analysis/check_reviewer_phase3_gpu_idle.py",
    "analysis/metric_panel_hardened.py",
    "analysis/prepare_cubochoric_stratified_dictionaries.py",
    "analysis/verify_reviewer_phase3a_clearance.py",
    "analysis/mark_reviewer_phase3_wrapper_status.py",
    "inference/infer_iso_embedding_sr_attn.py",
    "models/SR_4x4_from_4x1_ocrp_anchorless.py",
    "models/local_iso_embedding.py",
    "training/config_utils.py",
    "training/quaternion_dataset.py",
    "utils/symmetry_utils.py",
    "scripts/launch_reviewer_phase3_hook_control_telemetry_attempt9_tmux.sh",
    "scripts/run_reviewer_phase3_hook_control_telemetry_attempt9_tmux.sh",
    "tests/test_reviewer_phase3_hook_control_telemetry_attempt9.py",
    "scripts/launch_reviewer_phase3_hook_control_stable_angle_attempt10_tmux.sh",
    "scripts/run_reviewer_phase3_hook_control_stable_angle_attempt10_tmux.sh",
    "tests/test_reviewer_phase3_hook_control_stable_angle_attempt10.py",
    "scripts/launch_reviewer_phase3_attempt7_parity_probe_tmux.sh",
    "scripts/run_reviewer_phase3_attempt7_parity_probe_tmux.sh",
    "tests/test_reviewer_phase3_parity_probe.py",
)


def source_identity() -> dict[str, str]:
    return {name: sha256(ROOT / name) for name in SOURCE_FILES}


def verify_design_review(path: Path = DESIGN_REVIEW) -> str:
    if sha256(path) != EXPECTED_ATTEMPT10_DESIGN_REVIEW_SHA256:
        raise RuntimeError("Attempt-10 design review changed after independent clearance")
    design_path = ROOT / "Paper/reviews/phase3/hook_control_stable_angle_attempt10_design_rev2.md"
    if sha256(design_path) != EXPECTED_ATTEMPT10_DESIGN_SHA256:
        raise RuntimeError("Attempt-10 design changed after independent clearance")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    verdict_lines = [line for line in lines if "Verdict:" in line]
    if lines.count("Verdict: PASS") != 1 or verdict_lines != ["Verdict: PASS"]:
        raise RuntimeError("Independent design review must contain exactly one standalone Verdict: PASS")
    return sha256(path)


def reset_rng(seed: int, gpu: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.set_device(gpu)
    torch.cuda.manual_seed(seed)


def select_attempt7_outliers(result: dict[str, object]) -> list[list[int]]:
    sites = np.asarray(result["site_rc"], dtype=np.int64)
    errors = np.asarray(result["full_map_vs_saved_per_site_deg"], dtype=np.float64)
    tolerance = float(result["parity_tolerance_deg"])
    if sites.shape != (1024, 2) or errors.shape != (1024,):
        raise AssertionError("Pinned attempt-7 baseline must contain 1,024 sites")
    return sites[errors > tolerance].astype(int).tolist()


def verify_attempt8_input_identity(
    attempt8_identity: dict[str, dict[str, object]],
    current_identity: dict[str, dict[str, object]],
) -> None:
    prior_frozen = {key: value for key, value in attempt8_identity.items() if not key.startswith("source:")}
    current_frozen = {key: value for key, value in current_identity.items() if not key.startswith("source:")}
    if prior_frozen.keys() != current_frozen.keys():
        raise AssertionError("Attempt-8 and current frozen input identity fields differ")
    for key, prior in prior_frozen.items():
        current = current_frozen[key]
        fields = ("sample_id", "lr_shape", "hr_shape") if key == "sample" else (
            "path",
            "sha256",
            "size_bytes",
        )
        mismatched = [field for field in fields if prior.get(field) != current.get(field)]
        if mismatched:
            raise AssertionError(
                f"Attempt-8 frozen input identity differs for {key}: {', '.join(mismatched)}"
            )


def verify_attempt8_source_identity(
    attempt8_source_hashes: dict[str, str],
    current_source_hashes: dict[str, str],
) -> dict[str, dict[str, str]]:
    missing = sorted(set(attempt8_source_hashes) - set(current_source_hashes))
    mismatched = sorted(
        name
        for name, digest in attempt8_source_hashes.items()
        if current_source_hashes.get(name) != digest
    )
    unapproved = sorted(name for name in mismatched if name not in ATTEMPT8_SOURCE_ALLOWED_UPDATES)
    if missing or unapproved:
        raise AssertionError(
            f"Source identity differs from attempt 8; missing={missing}, unapproved_mismatches={unapproved}"
        )
    return {
        name: {
            "attempt8_sha256": attempt8_source_hashes[name],
            "current_sha256": current_source_hashes[name],
            "reason": ATTEMPT8_SOURCE_ALLOWED_UPDATES[name],
        }
        for name in mismatched
    }


def verify_attempt9_prior_record(
    current_identity: dict[str, dict[str, object]],
    current_source_hashes: dict[str, str],
) -> dict[str, object]:
    if sha256(ATTEMPT9_STATE) != EXPECTED_ATTEMPT9_STATE_SHA256:
        raise AssertionError("Attempt-9 run state changed from its independently reviewed record")
    if sha256(ATTEMPT9_RECEIPT) != EXPECTED_ATTEMPT9_RECEIPT_SHA256:
        raise AssertionError("Attempt-9 receipt changed from its independently reviewed record")
    if sha256(ATTEMPT9_COMPLETION_REVIEW) != EXPECTED_ATTEMPT9_COMPLETION_REVIEW_SHA256:
        raise AssertionError("Attempt-9 completion review changed from its independent HOLD")
    if "Verdict: HOLD" not in ATTEMPT9_COMPLETION_REVIEW.read_text(encoding="utf-8"):
        raise AssertionError("Attempt-9 completion review no longer records HOLD")
    state = json.loads(ATTEMPT9_STATE.read_text(encoding="utf-8"))
    receipt = json.loads(ATTEMPT9_RECEIPT.read_text(encoding="utf-8"))
    expected_state = {
        "status": "failed",
        "probe": "hook_control_telemetry_attempt9",
        "hook_control_status": "failed",
        "source_hashes_unchanged": True,
    }
    if any(state.get(key) != value for key, value in expected_state.items()):
        raise AssertionError("Attempt-9 run state does not record the reviewed telemetry stop")
    metrics = state.get("hook_control_metrics", {})
    if (
        metrics.get("site_count") != 1024
        or metrics.get("max_quaternion_component_abs_difference") != 0.0
        or metrics.get("sites_over_tolerance") != 11
        or metrics.get("max_deg") != 0.06852804124355316
        or len(metrics.get("per_site_angular_difference_deg", [])) != 1024
    ):
        raise AssertionError("Attempt-9 telemetry no longer matches the reviewed control result")
    if (
        receipt.get("runner_exit_status") != 1
        or receipt.get("runner_process_reaped") is not True
        or receipt.get("runner_term_sent") is not False
        or receipt.get("runner_kill_sent") is not False
        or receipt.get("run_state_update_status") != "checked"
        or receipt.get("hash_errors")
        or receipt.get("input_and_output_sha256", {}).get("run_state") != sha256(ATTEMPT9_STATE)
        or receipt.get("input_and_output_sha256", {}).get("result") is not None
        or ATTEMPT9_RESULT.exists()
    ):
        raise AssertionError("Attempt-9 receipt does not reconcile with its preserved stop record")
    verify_attempt8_input_identity(receipt["probe_input_identity"], current_identity)
    prior_sources = state.get("source_sha256_before", {})
    missing = sorted(set(prior_sources) - set(current_source_hashes))
    mismatched = sorted(
        name for name, digest in prior_sources.items() if current_source_hashes.get(name) != digest
    )
    if missing or mismatched:
        raise AssertionError(
            f"Attempt-9 source identity changed: missing={missing}, mismatched={mismatched}"
        )
    return {
        "state_sha256": EXPECTED_ATTEMPT9_STATE_SHA256,
        "receipt_sha256": EXPECTED_ATTEMPT9_RECEIPT_SHA256,
        "site_count": 1024,
        "attempt9_review_scope": "identical sampled quaternion components; angular metric invalid",
    }


def summarize_control_errors(
    per_site_deg: np.ndarray,
    site_rc: np.ndarray,
    quaternion_component_max_abs: float,
) -> dict[str, object]:
    values = np.asarray(per_site_deg, dtype=np.float64)
    sites = np.asarray(site_rc, dtype=np.int64)
    if values.shape != (1024,) or sites.shape != (1024, 2):
        raise ValueError("Hook control telemetry requires exactly 1,024 ordered sites")
    if not np.isfinite(values).all() or not np.isfinite(quaternion_component_max_abs):
        raise ValueError("Hook control telemetry contains non-finite values")
    maximum = float(np.max(values))
    max_indices = np.flatnonzero(np.isclose(values, maximum, rtol=0.0, atol=1e-12))
    return {
        "site_count": int(values.size),
        "site_rc": sites.astype(int).tolist(),
        "per_site_angular_difference_deg": values.tolist(),
        "max_deg": maximum,
        "mean_deg": float(np.mean(values)),
        "median_deg": float(np.median(values)),
        "p95_deg": float(np.percentile(values, 95)),
        "p99_deg": float(np.percentile(values, 99)),
        "sites_over_tolerance": int(np.count_nonzero(values > TOLERANCE_DEG)),
        "max_site_rc": sites[max_indices].astype(int).tolist(),
        "max_quaternion_component_abs_difference": float(quaternion_component_max_abs),
        "tolerance_deg": TOLERANCE_DEG,
    }


def write_state(path: Path, state: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".attempt10.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def record_control_before_gate(
    run_state_path: Path,
    run_state: dict[str, object],
    metrics: dict[str, object],
    elapsed_seconds: float,
    source_hashes_after: dict[str, str],
) -> None:
    run_state["hook_control_metrics"] = metrics
    run_state["hook_control_elapsed_seconds"] = float(elapsed_seconds)
    run_state["source_sha256_after_control"] = source_hashes_after
    run_state["source_hashes_unchanged"] = run_state["source_sha256_before"] == source_hashes_after
    run_state["hook_control_status"] = "passed" if metrics["max_deg"] <= TOLERANCE_DEG else "failed"
    write_state(run_state_path, run_state)


def persist_and_enforce_control_gate(
    run_state_path: Path,
    run_state: dict[str, object],
    metrics: dict[str, object],
    elapsed_seconds: float,
    source_hashes_after: dict[str, str],
) -> None:
    record_control_before_gate(
        run_state_path,
        run_state,
        metrics,
        elapsed_seconds,
        source_hashes_after,
    )
    if not run_state["source_hashes_unchanged"]:
        raise AssertionError("One or more design/source files changed during the control pair")
    if metrics["max_deg"] > TOLERANCE_DEG:
        raise AssertionError(
            f"Hook control exceeded {TOLERANCE_DEG} degrees; telemetry is preserved in run_state.json"
        )


def run(args: argparse.Namespace) -> dict[str, object]:
    design_review_sha256 = verify_design_review(DESIGN_REVIEW)
    started = time.monotonic()
    plan = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    if plan["revision"] != "2.18":
        raise AssertionError(f"Expected reviewer plan 2.18, found {plan['revision']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_state_path = args.output.parent / "run_state.json"
    if args.output.exists() or run_state_path.exists():
        raise FileExistsError("Refusing to reuse attempt-10 output or run-state path")
    run_state: dict[str, object] = {
        "phase": 3,
        "probe": "hook_control_stable_angle_attempt10",
        "status": "running",
        "gpu_index": args.gpu,
        "plan_revision": plan["revision"],
        "plan_sha256": plan["sha256"],
        "design_review_sha256": design_review_sha256,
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
    run_state["phase3a_cleared"] = bool(clearance)

    baseline_digest = sha256(ATTEMPT7_RESULT)
    if baseline_digest != EXPECTED_ATTEMPT7_RESULT_SHA256:
        raise AssertionError("Attempt-7 result changed from the reviewed baseline")
    baseline = json.loads(ATTEMPT7_RESULT.read_text(encoding="utf-8"))
    baseline_receipt = json.loads(ATTEMPT7_RECEIPT.read_text(encoding="utf-8"))
    baseline_state_path = ATTEMPT7_RESULT.parent / "run_state.json"
    baseline_state = json.loads(baseline_state_path.read_text(encoding="utf-8"))
    if (
        baseline_state.get("status") != "completed_probe"
        or baseline_state.get("result_sha256") != baseline_digest
        or baseline_receipt.get("input_and_output_sha256", {}).get("result") != baseline_digest
        or baseline_receipt.get("runner_exit_status") != 0
        or baseline_receipt.get("runner_process_reaped") is not True
        or baseline_receipt.get("runner_term_sent") is not False
        or baseline_receipt.get("runner_kill_sent") is not False
        or baseline_receipt.get("run_state_update_status") != "checked"
        or baseline_receipt.get("hash_errors")
    ):
        raise AssertionError("Attempt-7 result, run state and receipt do not reconcile")
    if validate_result_identity(ATTEMPT7_RESULT, baseline_receipt["probe_input_identity"]):
        raise AssertionError("Attempt-7 result inputs differ from its receipt identity")
    outliers = select_attempt7_outliers(baseline)
    if len(outliers) != 9:
        raise AssertionError(f"Expected nine attempt-7 full-map outliers; found {len(outliers)}")
    run_state["attempt7_result_sha256"] = baseline_digest
    run_state["attempt7_outlier_sites"] = outliers

    if ATTEMPT8_RESULT.exists() or not ATTEMPT8_RECEIPT.is_file():
        raise AssertionError("Attempt-8 artifacts are missing; refusing a repeat without its prior record")
    prior_receipt = json.loads(ATTEMPT8_RECEIPT.read_text(encoding="utf-8"))
    prior_state_path = ATTEMPT8_RESULT.parent / "run_state.json"
    prior_state = json.loads(prior_state_path.read_text(encoding="utf-8"))
    if (
        prior_receipt.get("runner_exit_status") != 1
        or prior_receipt.get("runner_process_reaped") is not True
        or prior_receipt.get("runner_term_sent") is not False
        or prior_receipt.get("runner_kill_sent") is not False
        or prior_receipt.get("run_state_update_status") != "checked"
        or prior_receipt.get("hash_errors")
        or prior_state.get("status") != "failed"
        or prior_receipt.get("input_and_output_sha256", {}).get("run_state") != sha256(prior_state_path)
        or prior_receipt.get("input_and_output_sha256", {}).get("runner_script")
        != sha256(ROOT / "analysis/run_reviewer_phase3_feature_path_diagnostic_attempt8.py")
    ):
        raise AssertionError("Attempt-8 stop artifacts do not match the reviewed failed control")

    input_identity, identity_errors = collect_probe_input_identity()
    if identity_errors:
        raise AssertionError(f"Current frozen sample/checkpoint identity failed: {identity_errors}")
    sources_before = source_identity()
    attempt9_record = verify_attempt9_prior_record(input_identity, sources_before)
    verify_attempt8_input_identity(prior_receipt["probe_input_identity"], input_identity)
    source_identity_exceptions = verify_attempt8_source_identity(
        prior_receipt["source_sha256"], sources_before
    )
    run_state["attempt9_prior_record"] = attempt9_record
    run_state["attempt8_source_identity_exceptions"] = source_identity_exceptions
    run_state["attempt8_receipt_sha256"] = sha256(ATTEMPT8_RECEIPT)
    run_state["attempt8_frozen_input_identity_sha256"] = {
        key: value.get("sha256")
        for key, value in prior_receipt["probe_input_identity"].items()
        if not key.startswith("source:") and value.get("sha256")
    }
    run_state["input_identity_sha256"] = {
        key: value.get("sha256") for key, value in input_identity.items() if value.get("sha256")
    }
    run_state["source_sha256_before"] = sources_before
    write_state(run_state_path, run_state)

    gpu_status = check_gpu_idle(args.gpu, EXPECTED_GPU_UUID, respect_visible_devices=True)
    if args.gpu != 0:
        raise AssertionError("Runner must see only the selected physical GPU as logical cuda:0")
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
        raise AssertionError("Unexpected FCC test sample or HR map shape")
    sites = np.asarray(baseline["site_rc"], dtype=np.int64)
    if not np.array_equal(sites, patch["sites"]):
        raise AssertionError("Fixed loader sites differ from attempt-7 coordinates")
    flat = sites[:, 0] * patch["hr"].shape[1] + sites[:, 1]
    if np.unique(flat).size != 1024 or np.any(sites < 0) or np.any(sites >= 256):
        raise AssertionError("Pinned attempt-7 sites are duplicate or outside the HR map")

    with mock_patch.object(
        CubochoricOptimizingLocalIsoDecoder,
        "_try_load_cached_table",
        lambda decoder: load_verified_production_cache(decoder, runtime_record),
    ):
        model.decoder = model._build_decoder()
    if model.decoder.num_starts != 2 or model.decoder.steps != 60:
        raise AssertionError("Production decoder settings differ from the pinned attempt-8 run")

    # Preserve attempt 8's no-grad recomputation and warmup order before the pair.
    probe_lr_flat, probe_lr_shape = _flatten_quat_chw(patch["lr_tensor"])
    with torch.no_grad():
        probe_encoded = model.encode(probe_lr_flat)
        probe_features, probe_hr_shape = model._forward_sr_features(
            lr_quats=probe_lr_flat,
            feat_lr=probe_encoded,
            lr_shape=probe_lr_shape,
            return_aux=False,
        )
    if tuple(probe_hr_shape) != (256, 256) or not torch.equal(
        probe_features.to(torch.float32), patch["features"].to(torch.float32)
    ):
        raise AssertionError("Attempt-7 no-grad feature warmup did not reproduce exactly")

    raw_lr = torch.from_numpy(np.array(patch["lr"], copy=True)).to(device=device, dtype=torch.float32)
    lr_flat, lr_shape = _flatten_quat_chw(raw_lr)
    if lr_shape != (64, 64) or tuple(lr_flat.shape) != (4096, 4):
        raise AssertionError("Raw saved LR input has an unexpected shape")

    captured_features: list[torch.Tensor] = []
    hook = model.decoder.register_forward_pre_hook(
        lambda _module, inputs: captured_features.append(inputs[0].detach().clone())
    )
    try:
        reset_rng(42, args.gpu)
        torch.cuda.synchronize()
        hooked_start = time.perf_counter()
        with torch.no_grad():
            with torch.enable_grad():
                hooked_prediction = model.forward_sr(lr_flat, lr_shape, normalize_input=True)
        torch.cuda.synchronize()
        hooked_elapsed = time.perf_counter() - hooked_start
    finally:
        hook.remove()
    if len(captured_features) != 1:
        raise AssertionError(f"Expected one decoder input capture, got {len(captured_features)}")

    reset_rng(42, args.gpu)
    torch.cuda.synchronize()
    unhooked_start = time.perf_counter()
    with torch.no_grad():
        with torch.enable_grad():
            unhooked_prediction = model.forward_sr(lr_flat, lr_shape, normalize_input=True)
    torch.cuda.synchronize()
    unhooked_elapsed = time.perf_counter() - unhooked_start

    hooked = quat_normalize(hooked_prediction.detach().cpu().numpy().reshape(256, 256, 4))
    unhooked = quat_normalize(unhooked_prediction.detach().cpu().numpy().reshape(256, 256, 4))
    hooked_sites = hooked[sites[:, 0], sites[:, 1]]
    unhooked_sites = unhooked[sites[:, 0], sites[:, 1]]
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))
    angular_errors = symmetry_misorientation_degrees(hooked_sites, unhooked_sites, ops)
    quaternion_component_max_abs = float(np.max(np.abs(hooked_sites - unhooked_sites)))
    metrics = summarize_control_errors(angular_errors, sites, quaternion_component_max_abs)
    metrics["hooked_site_quaternions"] = hooked_sites.astype(np.float32).tolist()
    metrics["unhooked_site_quaternions"] = unhooked_sites.astype(np.float32).tolist()
    metrics["hooked_forward_elapsed_seconds"] = float(hooked_elapsed)
    metrics["unhooked_forward_elapsed_seconds"] = float(unhooked_elapsed)
    metrics["comparison_completed_epoch_ns"] = time.time_ns()

    sources_after = source_identity()
    elapsed_before_gate = time.monotonic() - started
    persist_and_enforce_control_gate(
        run_state_path,
        run_state,
        metrics,
        elapsed_before_gate,
        sources_after,
    )

    config_path = Path(str(MATERIALS[0]["exp_dir"])) / "config_new.json"
    result = {
        "status": "completed_hook_control_stable_angle",
        "plan_revision": plan["revision"],
        "plan_sha256": plan["sha256"],
        "design_review_sha256": design_review_sha256,
        "phase3a_cleared": bool(clearance),
        "material": "fcc_in718",
        "sample_id": 0,
        "attempt7_result_sha256": baseline_digest,
        "attempt7_outlier_sites": outliers,
        "hook_control_metrics": metrics,
        "gpu_logical_index": args.gpu,
        "gpu_physical_index": 1,
        "gpu_name": torch.cuda.get_device_name(args.gpu),
        "gpu_idle_check": gpu_status,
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
        "source_sha256": sources_after,
        "elapsed_seconds": time.monotonic() - started,
    }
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
    write_state(run_state_path, run_state)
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
