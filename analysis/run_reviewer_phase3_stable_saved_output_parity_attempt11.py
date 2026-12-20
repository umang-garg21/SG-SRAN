#!/usr/bin/env python3
"""Measure stable saved-output parity from Attempt 10's stored production output."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402

PLAN = ROOT / "Paper/reviewer_revision_plan.md"
DESIGN = ROOT / "Paper/reviews/phase3/stable_saved_output_parity_attempt11_design_rev2.md"
DESIGN_REVIEW = ROOT / "Paper/reviews/phase3/design_review_stable_saved_output_parity_attempt11_rev2_independent_review.md"
ATTEMPT7 = ROOT / "analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7/result.json"
ATTEMPT10_DIR = ROOT / "analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10"
ATTEMPT10 = ATTEMPT10_DIR / "result.json"
ATTEMPT10_STATE = ATTEMPT10_DIR / "run_state.json"
ATTEMPT10_RECEIPT = ROOT / "analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10_receipt.json"
ATTEMPT10_COMPLETION = ROOT / "Paper/reviews/phase3/completion_review_hook_control_stable_angle_attempt10_addendum.md"
SR_PATH = ROOT / (
    "experiments/IN718/direct_reynolds_isometric_seed_runs/"
    "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/"
    "sr_quaternions/sample_000000_sr.npy"
)
LR_PATH = ROOT / (
    "experiments/IN718/direct_reynolds_isometric_seed_runs/"
    "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/"
    "sr_quaternions/sample_000000_lr.npy"
)
CHECKPOINT = ROOT / (
    "experiments/IN718/direct_reynolds_isometric_seed_runs/"
    "ocrp_direct_reynolds_isometric_l4_s42/checkpoints/best_model.pt"
)
CONFIG = ROOT / (
    "experiments/IN718/direct_reynolds_isometric_seed_runs/"
    "ocrp_direct_reynolds_isometric_l4_s42/config_new.json"
)
DICTIONARY = {
    "quaternion": ROOT / "out/decoder_lookup_tables/o_full_cubochoric_r1_c41d08225e4d98e7_quats.npy",
    "feature": ROOT / "out/decoder_lookup_tables/o_full_cubochoric_r1_c41d08225e4d98e7_feat.npy",
    "metadata": ROOT / "out/decoder_lookup_tables/o_full_cubochoric_r1_c41d08225e4d98e7_meta.json",
}
OLD_PLAN_SNAPSHOT = ROOT / "Paper/reviews/phase3/reviewer_revision_plan_rev2.18.md"
OLD_VERIFIER_SNAPSHOT = ROOT / "analysis/revisions/reviewer_phase3a_clearance_rev2_18.py"
OUTPUT_DEFAULT = ROOT / (
    "analysis/out/reviewer_phase3/"
    "stable_saved_output_parity_20261217_attempt11/result.json"
)

EXPECTED = {
    "plan_sha256": "ad3602d727ca65c7d876be7b356c47d51e15904b7e0a38477caf863d138104f3",
    "design_sha256": "e35522bd9f9c7e76950f17c3252be7d669694fc937e3b58638c80165d1b3bfad",
    "design_review_sha256": "817861ae97d31843ac73354eff6ee24d6378778e1f3ac9257b494ee10268bb72",
    "attempt7_sha256": "9cc78155dc6114879b817fc8717832d81127451f7136aaf7e83e564622d91302",
    "attempt10_sha256": "ab0097d40275e1e6dcaf20d57a8b1086dfa9f8797a5d61fbda9a06f79c26854f",
    "attempt10_state_sha256": "c4d5a272424678553300fe380bc85bfa0d15e8f83db5b42de17117c8182bf00f",
    "attempt10_receipt_sha256": "3de6d0632bcf8861c1a440513b6cfc0ec8f6b4bdad9a748400d9668e13a257d2",
    "attempt10_completion_sha256": "063a4b3b4226407a406049fa44994943e533ea593fe365cc087ebe29ac46ae78",
    "sr_sha256": "d1499be75c5f541bb33ad36624ef74ac671928bd425d4bdb51a10048f0e92808",
    "lr_sha256": "b26d45f804a2f3f45338e3ec1afa804ae709df775d80472cb86596f43348bd17",
    "checkpoint_sha256": "3690b68656e6c835736dab35819b6c327746d385b7c4eb89a503a79be6e8e576",
    "config_sha256": "7ec89edff77ebd7ee7e5de809ef9065a6c100a78813f1e764cbd97214fb68ae0",
    "dictionary_quaternion_sha256": "de14f48fe767a2ee792a8e6964fdd237dc34d9572ad99f0aecbbdfa57c0c6053",
    "dictionary_feature_sha256": "7b4352a92b4c9c181b30a4daa779b94dc558f34e085a8860828d981a3813c53d",
    "dictionary_metadata_sha256": "58a7a24d5ef5790b8b4132ff3bf9a51b26205dacfc97e6866c9a84f4c5643e9e",
    "old_plan_sha256": "62ad1e77f5b482c6a577248c190de725152f95c2603cb59e191eb5710ea673ea",
    "old_verifier_sha256": "ed7071cdd305dc9c60a7304198c25cc5e171a51a5b8921c1a9f0f00e2eebeb14",
    "current_verifier_sha256": "46846b3ac358d9d0f2f81f74b24920f883cb108cc39525cd557134ef14a9a6d0",
}

TOLERANCE_DEG = 0.02
CPU_WALL_LIMIT_SECONDS = 60.0
SOURCE_TRANSITIONS = {
    "Paper/reviewer_revision_plan.md": OLD_PLAN_SNAPSHOT,
    "analysis/verify_reviewer_phase3a_clearance.py": OLD_VERIFIER_SNAPSHOT,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise AssertionError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def validate_sites(attempt7_sites: np.ndarray, attempt10_sites: np.ndarray) -> np.ndarray:
    sites7 = np.asarray(attempt7_sites, dtype=np.int64)
    sites10 = np.asarray(attempt10_sites, dtype=np.int64)
    if sites7.shape != (1024, 2) or sites10.shape != (1024, 2):
        raise AssertionError("Both records must contain 1,024 row-column site coordinates")
    if not np.array_equal(sites7, sites10):
        raise AssertionError("Attempt-7 and Attempt-10 site coordinates/order differ")
    if np.any(sites7 < 0) or np.any(sites7 >= 256):
        raise AssertionError("A site lies outside the 256x256 saved SR map")
    flat = sites7[:, 0] * 256 + sites7[:, 1]
    if np.unique(flat).size != 1024:
        raise AssertionError("Site coordinates contain duplicates")
    return sites7


def compare_site_quaternions(
    forward_quaternions: np.ndarray,
    saved_quaternions: np.ndarray,
    operators: np.ndarray,
) -> np.ndarray:
    forward = np.asarray(forward_quaternions, dtype=np.float64)
    saved = np.asarray(saved_quaternions, dtype=np.float64)
    if forward.shape != (1024, 4) or saved.shape != forward.shape:
        raise ValueError("Forward and saved quaternion arrays must both have shape (1024, 4)")
    return symmetry_misorientation_degrees(forward, saved, operators)


def summarize_errors(errors: np.ndarray, tolerance_deg: float = TOLERANCE_DEG) -> dict[str, object]:
    values = np.asarray(errors, dtype=np.float64)
    if values.shape != (1024,) or not np.isfinite(values).all():
        raise ValueError("Expected 1,024 finite sitewise angular errors")
    return {
        "site_count": int(values.size),
        "max_deg": float(values.max()),
        "mean_deg": float(values.mean()),
        "median_deg": float(np.median(values)),
        "p95_deg": float(np.percentile(values, 95)),
        "p99_deg": float(np.percentile(values, 99)),
        "sites_over_tolerance": np.flatnonzero(values > tolerance_deg).astype(int).tolist(),
        "tolerance_deg": float(tolerance_deg),
        "gate_pass": bool(values.max() <= tolerance_deg),
    }


def verify_reviewed_inputs() -> dict[str, object]:
    if sha256(PLAN) != EXPECTED["plan_sha256"]:
        raise AssertionError("Proposed revision-2.19 plan changed after design review")
    if sha256(DESIGN) != EXPECTED["design_sha256"]:
        raise AssertionError("Attempt-11 design changed after independent review")
    if not EXPECTED["design_review_sha256"] or sha256(DESIGN_REVIEW) != EXPECTED["design_review_sha256"]:
        raise AssertionError("Attempt-11 independent design review identity is not pinned")
    verdicts = [line.strip() for line in DESIGN_REVIEW.read_text(encoding="utf-8").splitlines() if line.startswith("Verdict:")]
    if verdicts != ["Verdict: PASS"]:
        raise AssertionError("Attempt-11 design review must end in exactly one standalone PASS verdict")

    require_hash(ATTEMPT7, EXPECTED["attempt7_sha256"], "Attempt-7 result")
    require_hash(ATTEMPT10, EXPECTED["attempt10_sha256"], "Attempt-10 result")
    require_hash(ATTEMPT10_STATE, EXPECTED["attempt10_state_sha256"], "Attempt-10 run state")
    require_hash(ATTEMPT10_RECEIPT, EXPECTED["attempt10_receipt_sha256"], "Attempt-10 receipt")
    require_hash(ATTEMPT10_COMPLETION, EXPECTED["attempt10_completion_sha256"], "Attempt-10 completion review")

    attempt7 = load_json(ATTEMPT7)
    attempt10 = load_json(ATTEMPT10)
    state = load_json(ATTEMPT10_STATE)
    receipt = load_json(ATTEMPT10_RECEIPT)
    if attempt10.get("status") != "completed_hook_control_stable_angle":
        raise AssertionError("Attempt 10 did not record a completed stable-angle hook control")
    if attempt10.get("material") != "fcc_in718" or attempt10.get("sample_id") != 0:
        raise AssertionError("Attempt 10 is not the pinned FCC sample-0 run")
    if attempt10.get("attempt7_result_sha256") != EXPECTED["attempt7_sha256"]:
        raise AssertionError("Attempt 10 refers to a different Attempt-7 result")
    if state.get("status") != "completed_probe" or state.get("wrapper_exit_status") != 0:
        raise AssertionError("Attempt-10 run state does not show normal completion")
    if state.get("result_sha256") != EXPECTED["attempt10_sha256"]:
        raise AssertionError("Attempt-10 run state does not pin its result")
    if receipt.get("runner_exit_status") != 0 or receipt.get("runner_process_reaped") is not True:
        raise AssertionError("Attempt-10 receipt does not record a successful, reaped process")
    if receipt.get("runner_term_sent") is not False or receipt.get("runner_kill_sent") is not False:
        raise AssertionError("Attempt-10 receipt records forced process termination")
    if receipt.get("hash_errors"):
        raise AssertionError("Attempt-10 receipt contains hash errors")
    receipt_hashes = receipt.get("input_and_output_sha256", {})
    if not isinstance(receipt_hashes, dict) or receipt_hashes.get("result") != EXPECTED["attempt10_sha256"]:
        raise AssertionError("Attempt-10 receipt does not pin the result hash")
    if receipt_hashes.get("run_state") != EXPECTED["attempt10_state_sha256"]:
        raise AssertionError("Attempt-10 receipt does not pin the run-state hash")

    metrics = attempt10.get("hook_control_metrics", {})
    sites = validate_sites(attempt7.get("site_rc", []), metrics.get("site_rc", []))
    forward = np.asarray(metrics.get("unhooked_site_quaternions", []), dtype=np.float32)
    hooked = np.asarray(metrics.get("hooked_site_quaternions", []), dtype=np.float32)
    if forward.shape != (1024, 4) or hooked.shape != (1024, 4):
        raise AssertionError("Attempt-10 site quaternion arrays must each have shape (1024, 4)")
    if not np.isfinite(forward).all() or not np.isfinite(hooked).all():
        raise AssertionError("Attempt-10 site quaternion arrays contain non-finite values")
    if metrics.get("site_count") != 1024 or metrics.get("tolerance_deg") != TOLERANCE_DEG:
        raise AssertionError("Attempt-10 control scope or tolerance does not match the accepted record")

    if sha256(OLD_PLAN_SNAPSHOT) != EXPECTED["old_plan_sha256"]:
        raise AssertionError("Revision-2.18 plan snapshot does not preserve Attempt-10's input identity")
    if sha256(OLD_VERIFIER_SNAPSHOT) != EXPECTED["old_verifier_sha256"]:
        raise AssertionError("Revision-2.18 verifier snapshot does not preserve Attempt-10's input identity")
    if sha256(PLAN) != EXPECTED["plan_sha256"] or sha256(ROOT / "analysis/verify_reviewer_phase3a_clearance.py") != EXPECTED["current_verifier_sha256"]:
        raise AssertionError("Current plan/verifier identities differ from accepted revision 2.19")

    prior_source_hashes = attempt10.get("source_sha256", {})
    if not isinstance(prior_source_hashes, dict) or not prior_source_hashes:
        raise AssertionError("Attempt-10 result lacks its pinned source identity map")
    source_transitions: dict[str, dict[str, str]] = {}
    for relative, historical_hash in prior_source_hashes.items():
        current_path = ROOT / relative
        current_hash = sha256(current_path)
        if relative in SOURCE_TRANSITIONS:
            snapshot_hash = sha256(SOURCE_TRANSITIONS[relative])
            if snapshot_hash != historical_hash:
                raise AssertionError(f"Historical source snapshot mismatch for {relative}")
            source_transitions[relative] = {
                "attempt10_sha256": historical_hash,
                "snapshot_sha256": snapshot_hash,
                "current_sha256": current_hash,
            }
        elif current_hash != historical_hash:
            raise AssertionError(f"Unexpected Attempt-10 source identity change: {relative}")

    source_paths = attempt10.get("source_file_paths", {})
    source_hashes = attempt10.get("source_file_sha256", {})
    if set(source_paths) != {"hr_npy", "lr_npy", "sr_npy"} or set(source_hashes) != set(source_paths):
        raise AssertionError("Attempt-10 saved data source identity is incomplete")
    for name, path_text in source_paths.items():
        path = Path(path_text)
        expected_hash = source_hashes[name]
        if sha256(path) != expected_hash:
            raise AssertionError(f"Attempt-10 saved data source changed: {name}")

    required_current_files = {
        "saved_lr": (LR_PATH, EXPECTED["lr_sha256"]),
        "saved_sr": (SR_PATH, EXPECTED["sr_sha256"]),
        "checkpoint": (CHECKPOINT, EXPECTED["checkpoint_sha256"]),
        "config": (CONFIG, EXPECTED["config_sha256"]),
        "dictionary_quaternion": (DICTIONARY["quaternion"], EXPECTED["dictionary_quaternion_sha256"]),
        "dictionary_feature": (DICTIONARY["feature"], EXPECTED["dictionary_feature_sha256"]),
        "dictionary_metadata": (DICTIONARY["metadata"], EXPECTED["dictionary_metadata_sha256"]),
    }
    for name, (path, expected_hash) in required_current_files.items():
        require_hash(path, expected_hash, name)
    if attempt10.get("saved_prediction_sha256") != EXPECTED["sr_sha256"]:
        raise AssertionError("Attempt-10 saved-prediction identity differs from the pinned SR file")
    if attempt10.get("checkpoint_sha256") != EXPECTED["checkpoint_sha256"]:
        raise AssertionError("Attempt-10 checkpoint identity differs from the pinned checkpoint")
    if attempt10.get("config_sha256") != EXPECTED["config_sha256"]:
        raise AssertionError("Attempt-10 config identity differs from the pinned config")
    expected_dictionary = {
        "quaternion_sha256": EXPECTED["dictionary_quaternion_sha256"],
        "feature_sha256": EXPECTED["dictionary_feature_sha256"],
        "metadata_sha256": EXPECTED["dictionary_metadata_sha256"],
    }
    if attempt10.get("runtime_dictionary_hashes") != expected_dictionary:
        raise AssertionError("Attempt-10 runtime dictionary identity differs from the pinned tables")

    saved_sr = np.load(SR_PATH, allow_pickle=False, mmap_mode="r")
    saved_lr = np.load(LR_PATH, allow_pickle=False, mmap_mode="r")
    if saved_sr.shape != (256, 256, 4) or saved_sr.dtype != np.float32:
        raise AssertionError("Saved SR map must be float32 with shape (256, 256, 4)")
    if saved_lr.shape != (64, 64, 4) or saved_lr.dtype != np.float32:
        raise AssertionError("Saved LR map must be float32 with shape (64, 64, 4)")

    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))
    ops = np.asarray(ops)
    if ops.shape != (24, 4):
        raise AssertionError(f"Expected the 24 proper cubic operators, got {ops.shape}")
    operator_sha256 = hashlib.sha256(np.ascontiguousarray(ops).tobytes()).hexdigest()

    return {
        "attempt7": attempt7,
        "attempt10": attempt10,
        "sites": sites,
        "forward_site_quaternions": forward,
        "saved_sr": saved_sr,
        "source_transitions": source_transitions,
        "required_current_files": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, (path, _expected) in required_current_files.items()
        },
        "operator_quaternions": ops,
        "operator_sha256": operator_sha256,
        "source_identity": {
            relative: {"attempt10_sha256": old, "current_sha256": sha256(ROOT / relative)}
            for relative, old in prior_source_hashes.items()
        },
    }


def write_result(path: Path, result: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".attempt11.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def run(output: Path = OUTPUT_DEFAULT) -> dict[str, object]:
    started = time.monotonic()
    if output.exists() or output.parent.exists():
        raise FileExistsError(f"Attempt-11 output path is not fresh: {output}")
    verified = verify_reviewed_inputs()
    site_rows = verified["sites"]
    saved_sites = np.asarray(verified["saved_sr"][site_rows[:, 0], site_rows[:, 1]])
    forward_sites = np.asarray(verified["forward_site_quaternions"])
    errors = compare_site_quaternions(
        forward_sites,
        saved_sites,
        verified["operator_quaternions"],
    )
    summary = summarize_errors(errors)
    elapsed = time.monotonic() - started
    if elapsed > CPU_WALL_LIMIT_SECONDS:
        raise TimeoutError(f"Attempt 11 exceeded its {CPU_WALL_LIMIT_SECONDS:g}-second CPU cap")

    attempt7 = verified["attempt7"]
    attempt10 = verified["attempt10"]
    metrics10 = attempt10["hook_control_metrics"]
    result: dict[str, object] = {
        "status": "completed_stored_production_saved_output_parity",
        "attempt": 11,
        "plan_revision": "2.19",
        "plan_sha256": sha256(PLAN),
        "design_sha256": sha256(DESIGN),
        "design_review_sha256": sha256(DESIGN_REVIEW),
        "conclusion_scope": "Attempt-10 production forward_sr output; FCC IN718 sample 0; the same 1,024 ordered sites only",
        "does_not_establish": [
            "the cause of Attempt-7's saved-output discrepancy",
            "parity at unsampled pixels, other patches, or HCP material",
            "feature/query parity or any decoder-condition result",
        ],
        "attempt7_result_sha256": EXPECTED["attempt7_sha256"],
        "attempt10_result_sha256": EXPECTED["attempt10_sha256"],
        "attempt10_state_sha256": EXPECTED["attempt10_state_sha256"],
        "attempt10_receipt_sha256": EXPECTED["attempt10_receipt_sha256"],
        "attempt10_completion_sha256": EXPECTED["attempt10_completion_sha256"],
        "attempt10_output_path": "model.forward_sr(raw_lr, lr_shape, normalize_input=True)",
        "production_inference_call": "model.forward_sr(lr_flat, lr_shape=lr_shape, normalize_input=True)",
        "material": "fcc_in718",
        "sample_id": 0,
        "site_rc": site_rows.astype(int).tolist(),
        "forward_quaternions": forward_sites.astype(np.float32).tolist(),
        "saved_sr_quaternions": saved_sites.astype(np.float32).tolist(),
        "stable_misorientation_deg": errors.astype(float).tolist(),
        "summary": summary,
        "prior_attempt7_float32_full_map_vs_saved_deg_not_recomputed": attempt7[
            "full_map_vs_saved_per_site_deg"
        ],
        "prior_attempt7_metric_note": "Historical float32 arccos result; kept separate and not used as the stable Attempt-11 prediction.",
        "operator_convention": "conjugated_ops(proper_symmetry_quaternions(resolve_symmetry('O')))",
        "operator_count": int(verified["operator_quaternions"].shape[0]),
        "operator_dtype": str(verified["operator_quaternions"].dtype),
        "operator_array_sha256": verified["operator_sha256"],
        "stable_angle_helper_sha256": sha256(ROOT / "analysis/reviewer_phase3_stable_angle.py"),
        "metric_module_sha256": sha256(ROOT / "analysis/metric_panel_hardened.py"),
        "symmetry_module_sha256": sha256(ROOT / "utils/symmetry_utils.py"),
        "attempt10_hook_control_summary": {
            key: metrics10[key]
            for key in ("max_deg", "mean_deg", "p95_deg", "sites_over_tolerance", "tolerance_deg")
        },
        "source_transition_snapshots": verified["source_transitions"],
        "attempt10_source_identity": verified["source_identity"],
        "current_input_identity": verified["required_current_files"],
        "threshold_deg": TOLERANCE_DEG,
        "gpu_minutes_charged": 0,
        "cpu_wall_limit_seconds": CPU_WALL_LIMIT_SECONDS,
        "cpu_elapsed_seconds": elapsed,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }
    write_result(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    result = run(args.output.resolve())
    summary = result["summary"]
    print(
        f"Attempt 11 {result['status']}: max={summary['max_deg']:.12g} deg, "
        f"sites>{TOLERANCE_DEG:g}={len(summary['sites_over_tolerance'])}, "
        f"gate_pass={summary['gate_pass']}"
    )


if __name__ == "__main__":
    main()
