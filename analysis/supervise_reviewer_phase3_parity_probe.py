#!/usr/bin/env python3
"""Bound the saved-output parity probe and record a terminal receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.mark_reviewer_phase3_wrapper_status import mark_wrapper_status  # noqa: E402

PYTHON_CAP_SECONDS = 420
FINALIZATION_RESERVE_SECONDS = 45
RUNNER = ROOT / "analysis/run_reviewer_phase3_attempt7_parity_probe.py"
INPUTS = {
    "runtime_identity": ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json",
    "row_archive": ROOT / "analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz",
    "row_manifest": ROOT / "analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json",
    "phase3a_receipt": ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json",
    "phase3a_review": ROOT / "Paper/reviews/phase3/completion_review_03a_attempt5.md",
    "attempt6_run_state": ROOT / "analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt6/run_state.json",
}
SOURCES = (
    "Paper/reviewer_revision_plan.md",
    "Paper/reviews/phase3/parity_probe_design_attempt7_rev7.md",
    "analysis/run_reviewer_phase3_attempt7_parity_probe.py",
    "analysis/run_reviewer_phase3_decoder_diagnostics.py",
    "analysis/supervise_reviewer_phase3_parity_probe.py",
    "analysis/mark_reviewer_phase3_wrapper_status.py",
    "analysis/check_reviewer_phase3_gpu_idle.py",
    "analysis/metric_panel_hardened.py",
    "analysis/prepare_cubochoric_stratified_dictionaries.py",
    "analysis/verify_reviewer_phase3a_clearance.py",
    "inference/infer_iso_embedding_sr_attn.py",
    "models/SR_4x4_from_4x1_ocrp_anchorless.py",
    "models/local_iso_embedding.py",
    "training/config_utils.py",
    "training/quaternion_dataset.py",
    "utils/symmetry_utils.py",
    "scripts/launch_reviewer_phase3_attempt7_parity_probe_tmux.sh",
    "scripts/run_reviewer_phase3_attempt7_parity_probe_tmux.sh",
    "tests/test_reviewer_phase3_parity_probe.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_hash(path: Path) -> tuple[str | None, str | None]:
    try:
        if not path.is_file():
            return None, "missing"
        return sha256(path), None
    except Exception as exc:  # Keep the failure receipt writable if an input is unreadable.
        return None, f"{type(exc).__name__}: {exc}"


def collect_probe_input_identity() -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    identity_path = INPUTS["runtime_identity"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    runtime_record = next(
        record
        for record in identity["materials"].values()
        if record.get("material_key") == "fcc_in718"
    )
    config_path = Path(str(runtime_record["config_path"])).resolve()
    experiment_dir = config_path.parent
    summary_path = experiment_dir / "inference/test_best/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sample_record = next(row for row in summary["records"] if int(row["sample_id"]) == 0)

    paths = {
        **INPUTS,
        "config": config_path,
        "checkpoint": Path(str(runtime_record["checkpoint_path"])).resolve(),
        "dictionary_quaternions": Path(str(runtime_record["quaternion_path"])).resolve(),
        "dictionary_features": Path(str(runtime_record["feature_path"])).resolve(),
        "dictionary_metadata": Path(str(runtime_record["metadata_path"])).resolve(),
        "sample_summary": summary_path,
    }
    paths.update({f"source:{name}": ROOT / name for name in SOURCES})
    for field in ("lr_npy", "hr_npy", "sr_npy"):
        value = Path(str(sample_record[field])).expanduser()
        paths[{"lr_npy": "lr_input", "hr_npy": "hr_input", "sr_npy": "saved_prediction"}[field]] = (
            value.resolve() if value.is_absolute() else (ROOT / value).resolve()
        )

    expected_hashes = {
        "config": runtime_record["config_sha256"],
        "checkpoint": runtime_record["checkpoint_sha256"],
        "dictionary_quaternions": runtime_record["quaternion_sha256"],
        "dictionary_features": runtime_record["feature_sha256"],
        "dictionary_metadata": runtime_record["metadata_sha256"],
    }
    identity_records: dict[str, dict[str, object]] = {}
    errors: dict[str, str] = {}
    for name, path in paths.items():
        digest, error = safe_hash(path)
        if error:
            errors[name] = error
        record: dict[str, object] = {"path": str(path), "sha256": digest}
        if path.exists():
            stat = path.stat()
            record["size_bytes"] = stat.st_size
            record["mtime_ns"] = stat.st_mtime_ns
        identity_records[name] = record
        if name in expected_hashes and digest is not None and digest != expected_hashes[name]:
            errors[name] = "SHA-256 differs from the frozen runtime dictionary identity"
    identity_records["sample"] = {
        "sample_id": 0,
        "lr_shape": sample_record.get("lr_shape"),
        "hr_shape": sample_record.get("hr_shape"),
    }
    return identity_records, errors


def validate_result_identity(
    output: Path,
    input_identity: dict[str, dict[str, object]],
) -> dict[str, str]:
    if not output.is_file():
        return {}
    result = json.loads(output.read_text(encoding="utf-8"))
    expected = {
        "checkpoint_sha256": input_identity["checkpoint"]["sha256"],
        "config_sha256": input_identity["config"]["sha256"],
        "saved_prediction_sha256": input_identity["saved_prediction"]["sha256"],
    }
    errors = {
        key: f"result has {result.get(key)!r}; pre-run identity has {value!r}"
        for key, value in expected.items()
        if result.get(key) != value
    }
    expected_paths = {
        "checkpoint": input_identity["checkpoint"]["path"],
        "config": input_identity["config"]["path"],
    }
    for key, expected_path in expected_paths.items():
        result_path = Path(str(result.get(key, "")))
        if not result_path.is_absolute():
            result_path = ROOT / result_path
        if str(result_path.resolve()) != expected_path:
            errors[f"{key}_path"] = "Result path differs from pre-run input identity"
    sample_hashes = result.get("source_file_sha256", {})
    sample_paths = result.get("source_file_paths", {})
    for result_key, input_key in (("lr_npy", "lr_input"), ("hr_npy", "hr_input"), ("sr_npy", "saved_prediction")):
        if sample_hashes.get(result_key) != input_identity[input_key]["sha256"]:
            errors[f"source_file_sha256.{result_key}"] = "Result hash differs from pre-run input identity"
        if str(Path(str(sample_paths.get(result_key, ""))).resolve()) != input_identity[input_key]["path"]:
            errors[f"source_file_paths.{result_key}"] = "Result path differs from pre-run input identity"
    runtime_hashes = result.get("runtime_dictionary_hashes", {})
    for result_key, input_key in (
        ("quaternion_sha256", "dictionary_quaternions"),
        ("feature_sha256", "dictionary_features"),
        ("metadata_sha256", "dictionary_metadata"),
    ):
        if runtime_hashes.get(result_key) != input_identity[input_key]["sha256"]:
            errors[f"runtime_dictionary_hashes.{result_key}"] = "Result hash differs from pre-run input identity"
    runtime_paths = result.get("runtime_dictionary_paths", {})
    for result_key, input_key in (
        ("quaternion_path", "dictionary_quaternions"),
        ("feature_path", "dictionary_features"),
        ("metadata_path", "dictionary_metadata"),
    ):
        if str(Path(str(runtime_paths.get(result_key, ""))).resolve()) != input_identity[input_key]["path"]:
            errors[f"runtime_dictionary_paths.{result_key}"] = "Result path differs from pre-run input identity"
    return errors


def signal_runner_group(child: subprocess.Popen[bytes], signum: int) -> None:
    try:
        os.killpg(child.pid, signum)
    except ProcessLookupError:
        pass


def normalized_returncode(returncode: int | None) -> int:
    if returncode is None:
        return 125
    return 128 + abs(returncode) if returncode < 0 else returncode


def update_state_and_receipt(
    *,
    out_dir: Path,
    output: Path,
    receipt: Path,
    log: Path,
    start_ns: int,
    deadline_ns: int,
    runner_pid: int | None,
    runner_exit_status: int,
    runner_process_reaped: bool,
    term_sent: bool,
    kill_sent: bool,
    termination: dict[str, int | None],
    runner_script: Path,
    input_identity: dict[str, dict[str, object]],
    input_identity_errors: dict[str, str],
    test_finalizer_delay_seconds: float = 0.0,
) -> tuple[dict[str, object], bool, bool]:
    if test_finalizer_delay_seconds:
        time.sleep(test_finalizer_delay_seconds)

    state_update_status = "failed"
    state_update_error = None
    try:
        state = mark_wrapper_status(out_dir, runner_exit_status)
        expected = (
            "completed_probe"
            if runner_exit_status == 0
            else "timed_out"
            if runner_exit_status == 124
            else "failed"
        )
        state_path = out_dir / "run_state.json"
        on_disk = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            state.get("status") != expected
            or on_disk.get("status") != expected
            or on_disk.get("wrapper_exit_status") != runner_exit_status
        ):
            raise AssertionError("Terminal run state does not match runner exit status")
        state_update_status = "checked"
    except Exception as exc:
        state_update_error = f"{type(exc).__name__}: {exc}"

    digest_paths = {
        **INPUTS,
        "run_state": out_dir / "run_state.json",
        "result": output,
        "log": log,
        "runner_script": runner_script,
    }
    hashes: dict[str, str | None] = {}
    hash_errors: dict[str, str] = {}
    for name, path in digest_paths.items():
        digest, error = safe_hash(path)
        if name == "result" and error == "missing" and runner_exit_status != 0:
            error = None
        hashes[name] = digest
        if error:
            hash_errors[name] = error

    source_hashes: dict[str, str | None] = {}
    for name in SOURCES:
        digest, error = safe_hash(ROOT / name)
        source_hashes[name] = digest
        if error:
            hash_errors[f"source:{name}"] = error
        initial = input_identity.get(f"source:{name}", {}).get("sha256")
        if digest != initial:
            hash_errors[f"source_changed:{name}"] = "Source hash differs from its pre-run identity"

    for name, record in input_identity.items():
        if name == "sample":
            continue
        path = Path(str(record["path"]))
        try:
            stat = path.stat()
            if stat.st_size != record.get("size_bytes") or stat.st_mtime_ns != record.get("mtime_ns"):
                hash_errors[f"input_changed:{name}"] = "File size or mtime changed during the probe"
        except Exception as exc:
            hash_errors[f"input_stat:{name}"] = f"{type(exc).__name__}: {exc}"
    hash_errors.update(input_identity_errors)
    hash_errors.update(validate_result_identity(output, input_identity))

    written_ns = time.time_ns()
    payload: dict[str, object] = {
        "session_start_epoch_ns": start_ns,
        "session_deadline_epoch_ns": deadline_ns,
        "session_elapsed_seconds_at_receipt": (written_ns - start_ns) / 1e9,
        "runner_pid": runner_pid,
        "runner_exit_status": runner_exit_status,
        "runner_process_reaped": runner_process_reaped,
        "runner_term_sent": term_sent,
        "runner_kill_sent": kill_sent,
        "supervisor_received_signal": termination["signal"],
        "run_state_update_status": state_update_status,
        "run_state_update_error": state_update_error,
        "input_and_output_sha256": hashes,
        "probe_input_identity": input_identity,
        "source_sha256": source_hashes,
        "hash_errors": hash_errors,
        "receipt_written_epoch_ns": written_ns,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    on_time = receipt.stat().st_mtime_ns <= deadline_ns and written_ns <= deadline_ns
    process_ok = runner_pid is None or runner_process_reaped
    finalization_ok = (
        state_update_status == "checked"
        and on_time
        and process_ok
        and not hash_errors
        and not kill_sent
    )
    probe_passed = finalization_ok and runner_exit_status == 0 and output.is_file()
    return payload, finalization_ok, probe_passed


def supervise(args: argparse.Namespace) -> int:
    start_ns = int(args.start_epoch_ns)
    deadline_ns = int(args.deadline_epoch_ns)
    out_dir = args.output.resolve().parent
    output = args.output.resolve()
    receipt = args.receipt.resolve()
    log = args.log.resolve()
    runner_script = args.runner_script.resolve()
    if deadline_ns - start_ns != args.test_only_session_length_seconds * 1_000_000_000:
        raise AssertionError("Probe deadline does not match the recorded session length")
    if any(path.exists() for path in (out_dir, receipt, log)):
        raise FileExistsError("Refusing to overwrite a parity-probe output, receipt, or log")
    out_dir.mkdir(parents=True, exist_ok=False)

    termination: dict[str, int | None] = {"signal": None}

    def request_termination(signum: int, _frame: object) -> None:
        if termination["signal"] is None:
            termination["signal"] = signum

    signal.signal(signal.SIGTERM, request_termination)
    signal.signal(signal.SIGINT, request_termination)

    try:
        input_identity, input_identity_errors = collect_probe_input_identity()
    except Exception as exc:
        input_identity = {}
        input_identity_errors = {
            "identity_collection": f"{type(exc).__name__}: {exc}"
        }

    remaining_seconds = int((deadline_ns - time.time_ns()) / 1e9)
    runner_cap_seconds = (
        args.test_only_runner_cap_seconds
        if args.test_only_runner_cap_seconds is not None
        else PYTHON_CAP_SECONDS
    )
    runner_timeout = min(runner_cap_seconds, remaining_seconds - FINALIZATION_RESERVE_SECONDS)
    child: subprocess.Popen[bytes] | None = None
    runner_pid: int | None = None
    runner_status = 125
    term_sent = False
    kill_sent = False
    reaped = True
    try:
        if runner_timeout <= 0:
            raise TimeoutError("Insufficient time remained to start the probe and finalize its receipt")
        if input_identity_errors:
            raise AssertionError(f"Probe inputs failed identity checks: {input_identity_errors}")
        if termination["signal"] is not None:
            runner_status = 128 + int(termination["signal"])
            raise InterruptedError("Supervisor received termination before starting the runner")
        with log.open("xb") as log_handle:
            command = [
                sys.executable,
                str(runner_script),
                "--gpu",
                "0",
                "--output",
                str(output),
            ]
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            runner_pid = child.pid
            runner_deadline = min(
                deadline_ns - FINALIZATION_RESERVE_SECONDS * 1_000_000_000,
                time.time_ns() + runner_timeout * 1_000_000_000,
            )
            while child.poll() is None:
                if termination["signal"] is not None:
                    runner_status = 128 + int(termination["signal"])
                    term_sent = True
                    signal_runner_group(child, signal.SIGTERM)
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        kill_sent = True
                        signal_runner_group(child, signal.SIGKILL)
                        child.wait(timeout=2)
                    break
                if time.time_ns() >= runner_deadline:
                    runner_status = 124
                    term_sent = True
                    signal_runner_group(child, signal.SIGTERM)
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        kill_sent = True
                        signal_runner_group(child, signal.SIGKILL)
                        child.wait(timeout=2)
                    break
                time.sleep(0.1)
            if child.poll() is not None and runner_status == 125:
                runner_status = normalized_returncode(child.returncode)
        if child is not None:
            child.wait(timeout=0)
            reaped = child.poll() is not None
    except Exception as exc:
        with log.open("ab") as log_handle:
            log_handle.write(f"Supervisor failure: {type(exc).__name__}: {exc}\n".encode())
        if child is not None and child.poll() is None:
            term_sent = True
            signal_runner_group(child, signal.SIGTERM)
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                kill_sent = True
                signal_runner_group(child, signal.SIGKILL)
                child.wait(timeout=2)
        if child is not None:
            runner_status = normalized_returncode(child.returncode)
            reaped = child.poll() is not None

    payload, finalization_ok, probe_passed = update_state_and_receipt(
        out_dir=out_dir,
        output=output,
        receipt=receipt,
        log=log,
        start_ns=start_ns,
        deadline_ns=deadline_ns,
        runner_pid=runner_pid,
        runner_exit_status=runner_status,
        runner_process_reaped=reaped,
        term_sent=term_sent,
        kill_sent=kill_sent,
        termination=termination,
        runner_script=runner_script,
        input_identity=input_identity,
        input_identity_errors=input_identity_errors,
        test_finalizer_delay_seconds=args.test_only_finalizer_delay_seconds,
    )
    print(
        json.dumps(
            {
                "receipt": str(receipt),
                "finalization_ok": finalization_ok,
                "passed": probe_passed,
                "record": payload,
            },
            sort_keys=True,
        )
    )
    return 0 if probe_passed else (runner_status if runner_status != 0 else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-epoch-ns", type=int, required=True)
    parser.add_argument("--deadline-epoch-ns", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--runner-script", type=Path, default=RUNNER)
    parser.add_argument("--test-only-session-length-seconds", type=int, default=480)
    parser.add_argument("--test-only-runner-cap-seconds", type=int)
    parser.add_argument("--test-only-finalizer-delay-seconds", type=float, default=0.0)
    args = parser.parse_args()
    if args.test_only_finalizer_delay_seconds and args.runner_script.resolve() == RUNNER:
        parser.error("The finalizer-delay test hook requires a non-production runner script")
    if args.test_only_session_length_seconds != 480 and args.runner_script.resolve() == RUNNER:
        parser.error("The session-length test hook requires a non-production runner script")
    if args.test_only_runner_cap_seconds is not None and args.runner_script.resolve() == RUNNER:
        parser.error("The runner-cap test hook requires a non-production runner script")
    sys.exit(supervise(args))


if __name__ == "__main__":
    main()
