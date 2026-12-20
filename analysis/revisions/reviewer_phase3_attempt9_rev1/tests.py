import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis import run_reviewer_phase3_hook_control_telemetry_attempt9 as telemetry

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts/run_reviewer_phase3_hook_control_telemetry_attempt9_tmux.sh"
LAUNCHER = ROOT / "scripts/launch_reviewer_phase3_hook_control_telemetry_attempt9_tmux.sh"


def test_design_review_gate_requires_one_exact_pass_line(tmp_path):
    accepted = tmp_path / "accepted.md"
    accepted.write_text("Review\nVerdict: PASS\n", encoding="utf-8")
    assert telemetry.verify_design_review(accepted)

    for content in (
        "Verdict: HOLD\n",
        "Verdict: PASS\nVerdict: HOLD\n",
        "## Verdict: PASS\n",
        "Verdict: PASS\nVerdict: PASS\n",
    ):
        rejected = tmp_path / "rejected.md"
        rejected.write_text(content, encoding="utf-8")
        with pytest.raises(RuntimeError, match="exactly one standalone"):
            telemetry.verify_design_review(rejected)


def test_direct_runner_refuses_before_gpu_or_output_when_review_is_held(tmp_path, monkeypatch):
    review = tmp_path / "held.md"
    review.write_text("Verdict: HOLD\n", encoding="utf-8")
    monkeypatch.setattr(telemetry, "DESIGN_REVIEW", review)
    monkeypatch.setattr(
        telemetry,
        "check_gpu_idle",
        lambda *_args, **_kwargs: pytest.fail("GPU check must not run before design clearance"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA must not be initialized before design clearance"),
    )
    output = tmp_path / "out" / "result.json"
    with pytest.raises(RuntimeError, match="exactly one standalone"):
        telemetry.run(SimpleNamespace(gpu=0, output=output))
    assert not output.parent.exists()


def test_control_summary_preserves_order_distribution_and_max_sites():
    sites = np.column_stack((np.arange(1024) // 256, np.arange(1024) % 256))
    errors = np.zeros(1024, dtype=np.float64)
    errors[4] = 0.0201
    errors[17] = 0.11
    metrics = telemetry.summarize_control_errors(errors, sites, 0.25)
    assert metrics["site_count"] == 1024
    assert metrics["site_rc"] == sites.tolist()
    assert metrics["per_site_angular_difference_deg"] == errors.tolist()
    assert metrics["max_deg"] == pytest.approx(0.11)
    assert metrics["sites_over_tolerance"] == 2
    assert metrics["max_site_rc"] == [sites[17].tolist()]
    assert metrics["p95_deg"] == pytest.approx(0.0)
    assert metrics["p99_deg"] == pytest.approx(0.0)


def test_failed_control_metrics_are_written_before_stop(tmp_path):
    state_path = tmp_path / "run_state.json"
    state = {"status": "running", "source_sha256_before": {"runner": "same"}}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    sites = np.column_stack((np.arange(1024) // 256, np.arange(1024) % 256))
    errors = np.zeros(1024, dtype=np.float64)
    errors[701] = 0.03
    metrics = telemetry.summarize_control_errors(errors, sites, 0.01)

    with pytest.raises(AssertionError, match="telemetry is preserved"):
        telemetry.persist_and_enforce_control_gate(
            state_path,
            state,
            metrics,
            12.5,
            {"runner": "same"},
        )

    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["hook_control_metrics"]["max_deg"] == pytest.approx(0.03)
    assert saved["hook_control_metrics"]["max_site_rc"] == [sites[701].tolist()]
    assert saved["hook_control_metrics"]["sites_over_tolerance"] == 1
    assert saved["hook_control_status"] == "failed"
    assert saved["source_hashes_unchanged"] is True


def test_production_launcher_refuses_any_test_override():
    proc = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=ROOT,
        env={**os.environ, "PROBE_TEST_MODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 4
    assert "Refusing production launch" in proc.stderr


def test_wrapper_passes_four_minute_session_and_runner_cap(tmp_path):
    capture = tmp_path / "captured.json"
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "json.dump({'argv': sys.argv[1:], 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}, open(os.environ['CAPTURE'], 'w'))\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    start = time.time_ns()
    env = {
        **os.environ,
        "PROBE_TEST_MODE": "1",
        "PROBE_TEST_PYTHON": str(fake_python),
        "PROBE_TEST_OUTPUT": str(tmp_path / "out" / "result.json"),
        "PROBE_TEST_RECEIPT": str(tmp_path / "receipt.json"),
        "PROBE_TEST_LOG": str(tmp_path / "run.log"),
        "PROBE_TEST_RUNNER_SCRIPT": str(tmp_path / "runner.py"),
        "PROBE_TEST_SESSION_LENGTH_SECONDS": "240",
        "PROBE_TEST_RUNNER_CAP_SECONDS": "150",
        "PROBE_SESSION_START_EPOCH_NS": str(start),
        "PROBE_SESSION_DEADLINE_EPOCH_NS": str(start + 240 * 1_000_000_000),
        "CAPTURE": str(capture),
    }
    proc = subprocess.run(["bash", str(WRAPPER)], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    captured = json.loads(capture.read_text(encoding="utf-8"))
    args = captured["argv"]
    assert args[0].endswith("supervise_reviewer_phase3_parity_probe.py")
    assert args[args.index("--test-only-session-length-seconds") + 1] == "240"
    assert args[args.index("--test-only-runner-cap-seconds") + 1] == "150"
    assert captured["cuda_visible_devices"] == "GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"
