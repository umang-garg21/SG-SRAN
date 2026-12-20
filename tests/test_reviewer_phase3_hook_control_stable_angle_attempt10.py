import json
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis import run_reviewer_phase3_hook_control_stable_angle_attempt10 as telemetry
from analysis.reviewer_phase3_stable_angle import symmetry_misorientation_degrees

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts/run_reviewer_phase3_hook_control_stable_angle_attempt10_tmux.sh"
LAUNCHER = ROOT / "scripts/launch_reviewer_phase3_hook_control_stable_angle_attempt10_tmux.sh"


def pin_test_review(monkeypatch, path):
    monkeypatch.setattr(
        telemetry,
        "EXPECTED_ATTEMPT10_DESIGN_REVIEW_SHA256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_design_review_gate_requires_one_exact_pass_line(tmp_path, monkeypatch):
    accepted = tmp_path / "accepted.md"
    accepted.write_text("Review\nVerdict: PASS\n", encoding="utf-8")
    pin_test_review(monkeypatch, accepted)
    assert telemetry.verify_design_review(accepted)

    for content in (
        "Verdict: HOLD\n",
        "Verdict: PASS\nVerdict: HOLD\n",
        "## Verdict: PASS\n",
        "Verdict: PASS\nVerdict: PASS\n",
    ):
        rejected = tmp_path / "rejected.md"
        rejected.write_text(content, encoding="utf-8")
        pin_test_review(monkeypatch, rejected)
        with pytest.raises(RuntimeError, match="exactly one standalone"):
            telemetry.verify_design_review(rejected)


def test_direct_runner_refuses_before_gpu_or_output_when_review_is_held(tmp_path, monkeypatch):
    review = tmp_path / "held.md"
    review.write_text("Verdict: HOLD\n", encoding="utf-8")
    pin_test_review(monkeypatch, review)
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


def test_attempt8_input_identity_rejects_changed_saved_input_hash():
    prior = {
        "lr_input": {"path": "/fixed/lr.npy", "sha256": "a" * 64, "size_bytes": 100},
        "sample": {"sample_id": 0, "lr_shape": [64, 64], "hr_shape": [256, 256]},
        "source:analysis/old.py": {"sha256": "b" * 64},
    }
    current = {
        **prior,
        "lr_input": {"path": "/fixed/lr.npy", "sha256": "c" * 64, "size_bytes": 100},
    }
    with pytest.raises(AssertionError, match="lr_input: sha256"):
        telemetry.verify_attempt8_input_identity(prior, current)


def test_attempt8_source_identity_rejects_changed_shared_code():
    with pytest.raises(AssertionError, match="unapproved_mismatches=.*model.py"):
        telemetry.verify_attempt8_source_identity(
            {"models/model.py": "a" * 64},
            {"models/model.py": "b" * 64},
        )


def test_attempt8_source_identity_records_only_plan_status_exceptions():
    prior = {
        "Paper/reviewer_revision_plan.md": "a" * 64,
        "analysis/verify_reviewer_phase3a_clearance.py": "b" * 64,
        "models/model.py": "c" * 64,
    }
    current = {
        "Paper/reviewer_revision_plan.md": "d" * 64,
        "analysis/verify_reviewer_phase3a_clearance.py": "e" * 64,
        "models/model.py": "c" * 64,
    }
    exceptions = telemetry.verify_attempt8_source_identity(prior, current)
    assert set(exceptions) == {
        "Paper/reviewer_revision_plan.md",
        "analysis/verify_reviewer_phase3a_clearance.py",
    }
    assert exceptions["Paper/reviewer_revision_plan.md"]["attempt8_sha256"] == "a" * 64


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


def _axis_angle(axis, degrees):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    half = np.deg2rad(degrees) / 2.0
    return np.concatenate(([np.cos(half)], axis * np.sin(half)))


def _hamilton(left, right):
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def test_stable_angle_identical_1024_float32_quaternions():
    rng = np.random.default_rng(20261217)
    q = rng.normal(size=(1024, 4)).astype(np.float32)
    ops = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    errors = symmetry_misorientation_degrees(q, q, ops)
    assert errors.shape == (1024,)
    assert np.max(errors) < 1e-12
    assert np.count_nonzero(errors > telemetry.TOLERANCE_DEG) == 0


def test_stable_angle_matches_float64_dot_reference_for_noncommuting_quaternions():
    from analysis.metric_panel_hardened import conjugated_ops
    from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry

    rng = np.random.default_rng(23)
    pred = rng.normal(size=(9, 4))
    target = rng.normal(size=(9, 4))
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))
    actual = symmetry_misorientation_degrees(pred, target, ops)

    pred /= np.linalg.norm(pred, axis=1, keepdims=True)
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    ops = np.asarray(ops, dtype=np.float64)
    ops /= np.linalg.norm(ops, axis=1, keepdims=True)
    reference = []
    for p, t in zip(pred, target):
        dots = []
        for op in ops:
            transformed = _hamilton(op, t)
            dots.append(abs(float(np.dot(p, transformed))))
        reference.append(np.rad2deg(2.0 * np.arccos(np.clip(max(dots), 0.0, 1.0))))
    np.testing.assert_allclose(actual, reference, atol=1e-8, rtol=0.0)


def test_stable_angle_known_rotation_symmetry_and_antipodal_sign():
    identity = np.array([[1.0, 0.0, 0.0, 0.0]])
    target = np.array([[0.8, 0.2, -0.3, 0.4]], dtype=np.float32)
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    delta = _axis_angle([1.0, 2.0, -3.0], 1.0)
    pred = _hamilton(delta, target[0])[None, :]
    assert symmetry_misorientation_degrees(pred, target, identity)[0] == pytest.approx(
        1.0, abs=1e-8
    )
    assert symmetry_misorientation_degrees(target, -target, identity)[0] < 1e-12

    from analysis.metric_panel_hardened import conjugated_ops
    from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry

    cubic_ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry("O")))
    symmetry_equivalent = _hamilton(np.asarray(cubic_ops[7], dtype=np.float64), target[0])
    assert symmetry_misorientation_degrees(
        symmetry_equivalent[None, :], target, cubic_ops
    )[0] < 1e-12


@pytest.mark.parametrize(("degrees", "expected_pass"), [(0.01999, True), (0.02001, False)])
def test_stable_angle_resolves_unchanged_gate_boundary(degrees, expected_pass):
    identity = np.array([[1.0, 0.0, 0.0, 0.0]])
    target = np.array([[1.0, 0.0, 0.0, 0.0]])
    pred = _axis_angle([0.0, 0.0, 1.0], degrees)[None, :]
    error = float(symmetry_misorientation_degrees(pred, target, identity)[0])
    assert (error <= telemetry.TOLERANCE_DEG) is expected_pass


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


def test_launcher_refuses_held_review_before_gpu_preflight_or_tmux(tmp_path):
    held_review = tmp_path / "held.md"
    held_review.write_text("Verdict: HOLD\n", encoding="utf-8")
    launcher_text = LAUNCHER.read_text(encoding="utf-8")
    reviewed_path = 'DESIGN_REVIEW="$ROOT/Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev2_independent_review.md"'
    assert reviewed_path in launcher_text
    test_launcher = tmp_path / "launcher.sh"
    test_launcher.write_text(
        launcher_text.replace(reviewed_path, f'DESIGN_REVIEW="{held_review}"'),
        encoding="utf-8",
    )

    out_dir = ROOT / "analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10"
    receipt = ROOT / "analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10_receipt.json"
    log = Path("/tmp/reviewer_phase3_hook_control_stable_angle_20261217_attempt10.log")
    assert not out_dir.exists() and not receipt.exists() and not log.exists()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    timeout_called = tmp_path / "timeout_called"
    tmux_called = tmp_path / "tmux_called"
    for command, marker in (("timeout", timeout_called), ("tmux", tmux_called)):
        stub = bin_dir / command
        stub.write_text(f"#!/bin/sh\nprintf called > '{marker}'\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    proc = subprocess.run(
        ["bash", str(test_launcher)], cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 5
    assert "Independent design review has not cleared" in proc.stderr
    assert not out_dir.exists() and not receipt.exists() and not log.exists()
    assert not timeout_called.exists()
    assert not tmux_called.exists()


def make_wrapper_test_python(path):
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "if len(sys.argv) > 1 and sys.argv[1] == '-c':\n"
        "    p = os.environ['PROBE_TEST_DESIGN_REVIEW']\n"
        "    lines = [x.strip() for x in open(p, encoding='utf-8').read().splitlines()]\n"
        "    verdicts = [x for x in lines if 'Verdict:' in x]\n"
        "    sys.exit(0 if lines.count('Verdict: PASS') == 1 and verdicts == ['Verdict: PASS'] else 1)\n"
        "json.dump({'argv': sys.argv[1:], 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}, open(os.environ['CAPTURE'], 'w'))\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_wrapper_refuses_held_review_before_supervisor_or_artifacts(tmp_path):
    capture = tmp_path / "captured.json"
    fake_python = tmp_path / "fake_python"
    review = tmp_path / "held.md"
    review.write_text("Verdict: HOLD\n", encoding="utf-8")
    make_wrapper_test_python(fake_python)
    output = tmp_path / "out" / "result.json"
    receipt = tmp_path / "receipt.json"
    log = tmp_path / "run.log"
    start = time.time_ns()
    env = {
        **os.environ,
        "PROBE_TEST_MODE": "1",
        "PROBE_TEST_PYTHON": str(fake_python),
        "PROBE_TEST_OUTPUT": str(output),
        "PROBE_TEST_RECEIPT": str(receipt),
        "PROBE_TEST_LOG": str(log),
        "PROBE_TEST_RUNNER_SCRIPT": str(tmp_path / "runner.py"),
        "PROBE_TEST_DESIGN_REVIEW": str(review),
        "PROBE_TEST_SESSION_LENGTH_SECONDS": "240",
        "PROBE_TEST_RUNNER_CAP_SECONDS": "150",
        "PROBE_SESSION_START_EPOCH_NS": str(start),
        "PROBE_SESSION_DEADLINE_EPOCH_NS": str(start + 240 * 1_000_000_000),
        "CAPTURE": str(capture),
    }
    proc = subprocess.run(["bash", str(WRAPPER)], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 6
    assert "Independent design review has not cleared" in proc.stderr
    assert not capture.exists()
    assert not output.parent.exists()
    assert not receipt.exists()
    assert not log.exists()


def test_wrapper_passes_four_minute_session_and_runner_cap(tmp_path):
    capture = tmp_path / "captured.json"
    fake_python = tmp_path / "fake_python"
    review = tmp_path / "pass.md"
    review.write_text("Review\nVerdict: PASS\n", encoding="utf-8")
    make_wrapper_test_python(fake_python)
    start = time.time_ns()
    env = {
        **os.environ,
        "PROBE_TEST_MODE": "1",
        "PROBE_TEST_PYTHON": str(fake_python),
        "PROBE_TEST_OUTPUT": str(tmp_path / "out" / "result.json"),
        "PROBE_TEST_RECEIPT": str(tmp_path / "receipt.json"),
        "PROBE_TEST_LOG": str(tmp_path / "run.log"),
        "PROBE_TEST_RUNNER_SCRIPT": str(tmp_path / "runner.py"),
        "PROBE_TEST_DESIGN_REVIEW": str(review),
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
