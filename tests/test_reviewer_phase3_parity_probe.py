import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis import check_reviewer_phase3_gpu_idle as gpu_idle
from analysis.check_reviewer_phase3_gpu_idle import check_gpu_idle, parse_gpu_status
from analysis.run_reviewer_phase3_attempt7_parity_probe import (
    assess_batching_attribution,
    load_verified_production_cache,
)
from analysis.supervise_reviewer_phase3_parity_probe import (
    collect_probe_input_identity,
    validate_result_identity,
)

ROOT = Path(__file__).resolve().parents[1]
SUPERVISOR = ROOT / "analysis/supervise_reviewer_phase3_parity_probe.py"
WRAPPER = ROOT / "scripts/run_reviewer_phase3_attempt7_parity_probe_tmux.sh"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_gpu_idle_gate_checks_uuid_usage_memory_and_processes():
    status = parse_gpu_status(
        "GPU-test, 0 %, 128 MiB",
        "",
        expected_uuid="GPU-test",
    )
    assert status["active_compute_pids"] == []

    with pytest.raises(RuntimeError, match="UUID mismatch"):
        parse_gpu_status("GPU-other, 0 %, 128 MiB", "", expected_uuid="GPU-test")
    with pytest.raises(RuntimeError, match="not idle"):
        parse_gpu_status("GPU-test, 1 %, 128 MiB", "", expected_uuid="GPU-test")
    with pytest.raises(RuntimeError, match="not idle"):
        parse_gpu_status("GPU-test, 0 %, 1024 MiB", "", expected_uuid="GPU-test")
    with pytest.raises(RuntimeError, match="not idle"):
        parse_gpu_status("GPU-test, 0 %, 128 MiB", "1234", expected_uuid="GPU-test")


def test_gpu_idle_gate_requires_only_pinned_device_visible(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        check_gpu_idle(0, "GPU-test", respect_visible_devices=True)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    replies = iter(
        [
            SimpleNamespace(stdout="GPU-test, 0, 128\n"),
            SimpleNamespace(stdout=""),
        ]
    )
    monkeypatch.setattr(gpu_idle.subprocess, "run", lambda *args, **kwargs: next(replies))
    status = check_gpu_idle(0, "GPU-test", respect_visible_devices=True)
    assert status["gpu_uuid"] == "GPU-test"
    assert status["nvidia_smi_selector"] == "GPU-test"


def test_batching_attribution_requires_all_full_map_sites_to_pass():
    query_error = np.array([0.311533, 0.01, 0.02])
    full_map_error = np.array([0.01, 0.021, 0.01])
    result = assess_batching_attribution(query_error, full_map_error)
    assert result["prior_query_only_max_reproduced_to_six_decimals"] is True
    assert result["full_map_all_sites_pass"] is False
    assert result["specific_mismatch_explained_by_batching"] is False

    full_map_error[1] = 0.02
    result = assess_batching_attribution(query_error, full_map_error)
    assert result["full_map_all_sites_pass"] is True
    assert result["specific_mismatch_explained_by_batching"] is True


def test_read_only_cache_loader_uses_verified_files_and_fails_closed(tmp_path):
    quats = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    features = np.array([[1, 2], [3, 4]], dtype=np.float32)
    q_path = tmp_path / "quats.npy"
    f_path = tmp_path / "features.npy"
    m_path = tmp_path / "metadata.json"
    np.save(q_path, quats)
    np.save(f_path, features)
    metadata = {"group": "O", "target_dim": 2}
    m_path.write_text(json.dumps(metadata), encoding="utf-8")

    class DummyDecoder:
        target_dim = 2

        def __init__(self):
            self.encoder = SimpleNamespace(
                embedding=SimpleNamespace(group_mats=torch.empty((1,), device="cpu"))
            )

        def _cache_paths(self):
            return q_path, f_path, m_path

        def _cache_metadata(self):
            return metadata

    identity = {
        "quaternion_path": str(q_path),
        "feature_path": str(f_path),
        "metadata_path": str(m_path),
        "expected_metadata": metadata,
        "quaternion_sha256": _hash(q_path),
        "feature_sha256": _hash(f_path),
        "metadata_sha256": _hash(m_path),
    }
    loaded_q, loaded_f = load_verified_production_cache(DummyDecoder(), identity)
    torch.testing.assert_close(loaded_q, torch.tensor(quats))
    torch.testing.assert_close(loaded_f, torch.tensor(features))

    identity["feature_sha256"] = "changed"
    with pytest.raises(AssertionError, match="changed before read-only loading"):
        load_verified_production_cache(DummyDecoder(), identity)


def test_receipt_input_identity_covers_config_checkpoint_samples_and_tables(tmp_path):
    identity, errors = collect_probe_input_identity()
    assert errors == {}
    for key in (
        "config",
        "checkpoint",
        "lr_input",
        "hr_input",
        "saved_prediction",
        "dictionary_quaternions",
        "dictionary_features",
        "dictionary_metadata",
    ):
        assert identity[key]["sha256"]
        assert Path(identity[key]["path"]).is_file()

    result = {
        "checkpoint": str(identity["checkpoint"]["path"]),
        "checkpoint_sha256": identity["checkpoint"]["sha256"],
        "config": str(identity["config"]["path"]),
        "config_sha256": identity["config"]["sha256"],
        "saved_prediction_sha256": identity["saved_prediction"]["sha256"],
        "source_file_sha256": {
            "lr_npy": identity["lr_input"]["sha256"],
            "hr_npy": identity["hr_input"]["sha256"],
            "sr_npy": identity["saved_prediction"]["sha256"],
        },
        "source_file_paths": {
            "lr_npy": identity["lr_input"]["path"],
            "hr_npy": identity["hr_input"]["path"],
            "sr_npy": identity["saved_prediction"]["path"],
        },
        "runtime_dictionary_hashes": {
            "quaternion_sha256": identity["dictionary_quaternions"]["sha256"],
            "feature_sha256": identity["dictionary_features"]["sha256"],
            "metadata_sha256": identity["dictionary_metadata"]["sha256"],
        },
        "runtime_dictionary_paths": {
            "quaternion_path": identity["dictionary_quaternions"]["path"],
            "feature_path": identity["dictionary_features"]["path"],
            "metadata_path": identity["dictionary_metadata"]["path"],
        },
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    assert validate_result_identity(result_path, identity) == {}

    result["config_sha256"] = "wrong"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    assert "config_sha256" in validate_result_identity(result_path, identity)


def _run_supervisor_with_fake_runner(
    tmp_path,
    *,
    delay_seconds=0.0,
    runner_source=None,
    runner_cap_seconds=None,
    outer_timeout_seconds=None,
    outer_kill_after_seconds=5,
    session_length_seconds=60,
):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(
        runner_source or "import time\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    output = tmp_path / "probe" / "result.json"
    receipt = tmp_path / "receipt.json"
    log = tmp_path / "probe.log"
    start_ns = time.time_ns()
    deadline_ns = start_ns + session_length_seconds * 1_000_000_000
    command = [
        sys.executable,
        str(SUPERVISOR),
        "--start-epoch-ns",
        str(start_ns),
        "--deadline-epoch-ns",
        str(deadline_ns),
        "--output",
        str(output),
        "--receipt",
        str(receipt),
        "--log",
        str(log),
        "--runner-script",
        str(runner),
        "--test-only-session-length-seconds",
        str(session_length_seconds),
    ]
    if delay_seconds:
        command.extend(["--test-only-finalizer-delay-seconds", str(delay_seconds)])
    if runner_cap_seconds is not None:
        command.extend(["--test-only-runner-cap-seconds", str(runner_cap_seconds)])
    if outer_timeout_seconds is not None:
        command = [
            "timeout",
            "--signal=TERM",
            f"--kill-after={outer_kill_after_seconds}s",
            f"{outer_timeout_seconds}s",
            *command,
        ]
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return process, receipt, output, start_ns, deadline_ns


def test_production_timeout_wrapper_finalizes_after_term(tmp_path):
    wrapper = WRAPPER.read_text(encoding="utf-8")
    reserve_seconds = int(
        next(line.split("=", 1)[1] for line in wrapper.splitlines() if line.startswith("FINALIZATION_RESERVE_SECONDS="))
    )
    kill_after_seconds = int(
        next(line.split("=", 1)[1] for line in wrapper.splitlines() if line.startswith("OUTER_KILL_AFTER_SECONDS="))
    )
    deadline_margin_seconds = int(
        next(line.split("=", 1)[1] for line in wrapper.splitlines() if line.startswith("MIN_DEADLINE_MARGIN_SECONDS="))
    )
    assert kill_after_seconds + deadline_margin_seconds == reserve_seconds

    runner = tmp_path / "fake_runner.py"
    marker = tmp_path / "runner_started"
    runner.write_text(
        "import os, time\nfrom pathlib import Path\n"
        "Path(os.environ['PROBE_TEST_RUNNER_MARKER']).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    output = tmp_path / "probe" / "result.json"
    receipt = tmp_path / "receipt.json"
    log = tmp_path / "probe.log"
    start_ns = time.time_ns()
    session_length_seconds = 80
    deadline_ns = start_ns + session_length_seconds * 1_000_000_000
    env = os.environ.copy()
    env.update(
        {
            "PROBE_SESSION_START_EPOCH_NS": str(start_ns),
            "PROBE_SESSION_DEADLINE_EPOCH_NS": str(deadline_ns),
            "PROBE_TEST_MODE": "1",
            "PROBE_TEST_PYTHON": sys.executable,
            "PROBE_TEST_OUTPUT": str(output),
            "PROBE_TEST_RECEIPT": str(receipt),
            "PROBE_TEST_LOG": str(log),
            "PROBE_TEST_RUNNER_SCRIPT": str(runner),
            "PROBE_TEST_SESSION_LENGTH_SECONDS": str(session_length_seconds),
            "PROBE_TEST_FINALIZER_DELAY_SECONDS": "3.5",
            "PROBE_TEST_RUNNER_MARKER": str(marker),
        }
    )
    completed = subprocess.run(
        ["bash", str(WRAPPER)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=40,
        check=False,
    )

    assert completed.returncode == 124, (completed.stdout.decode(), completed.stderr.decode())
    assert marker.is_file(), "The production wrapper did not start the fake runner before TERM"
    record = json.loads(receipt.read_text(encoding="utf-8"))
    state = json.loads((receipt.parent / "probe/run_state.json").read_text(encoding="utf-8"))
    finalizer_summary = json.loads(completed.stdout.decode().strip().splitlines()[-1])
    receipt_mtime_ns = receipt.stat().st_mtime_ns
    assert record["session_start_epoch_ns"] == start_ns
    assert record["session_deadline_epoch_ns"] == deadline_ns
    assert record["runner_process_reaped"] is True
    assert record["runner_term_sent"] is True
    assert record["runner_kill_sent"] is False
    assert record["supervisor_received_signal"] == signal.SIGTERM
    assert record["run_state_update_status"] == "checked"
    assert record["hash_errors"] == {}
    assert finalizer_summary["finalization_ok"] is True
    assert finalizer_summary["passed"] is False
    assert start_ns < record["receipt_written_epoch_ns"] <= deadline_ns
    assert receipt_mtime_ns <= deadline_ns
    assert receipt_mtime_ns < deadline_ns - deadline_margin_seconds * 1_000_000_000
    assert state["status"] == "failed"
    assert state["wrapper_exit_status"] == 143


def test_production_launcher_rejects_wrapper_test_overrides():
    launcher = ROOT / "scripts/launch_reviewer_phase3_attempt7_parity_probe_tmux.sh"
    env = os.environ.copy()
    env["PROBE_TEST_MODE"] = "1"
    completed = subprocess.run(
        ["bash", str(launcher)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 4
    assert b"Refusing production launch while probe test overrides are set" in completed.stderr


def test_supervisor_internal_timeout_writes_timed_out_receipt(tmp_path):
    process, receipt, _output, _start_ns, deadline_ns = _run_supervisor_with_fake_runner(
        tmp_path,
        runner_cap_seconds=1,
    )
    stdout, stderr = process.communicate(timeout=12)

    assert process.returncode == 124, (stdout.decode(), stderr.decode())
    record = json.loads(receipt.read_text(encoding="utf-8"))
    state = json.loads((receipt.parent / "probe/run_state.json").read_text(encoding="utf-8"))
    assert record["runner_exit_status"] == 124
    assert record["runner_process_reaped"] is True
    assert record["run_state_update_status"] == "checked"
    assert record["receipt_written_epoch_ns"] <= deadline_ns
    assert state["status"] == "timed_out"


def test_supervisor_early_runner_failure_still_writes_receipt(tmp_path):
    process, receipt, _output, _start_ns, deadline_ns = _run_supervisor_with_fake_runner(
        tmp_path,
        runner_source="raise SystemExit(2)\n",
    )
    stdout, stderr = process.communicate(timeout=12)

    assert process.returncode == 2, (stdout.decode(), stderr.decode())
    record = json.loads(receipt.read_text(encoding="utf-8"))
    state = json.loads((receipt.parent / "probe/run_state.json").read_text(encoding="utf-8"))
    assert record["runner_exit_status"] == 2
    assert record["runner_process_reaped"] is True
    assert record["run_state_update_status"] == "checked"
    assert record["receipt_written_epoch_ns"] <= deadline_ns
    assert state["status"] == "failed"
    assert state["wrapper_exit_status"] == 2
