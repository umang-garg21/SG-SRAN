import json
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis import run_reviewer_phase3_decoder_diagnostics as diagnostics


class _ZeroEncoder:
    def encode(self, quaternions):
        return torch.zeros((quaternions.shape[0], 1), dtype=quaternions.dtype)


def test_prediction_metrics_preserve_small_nonzero_orientation_error():
    angle = np.deg2rad(0.01) / 2.0
    prediction = torch.tensor(
        [[np.cos(angle), 0.0, 0.0, np.sin(angle)]], dtype=torch.float32
    )
    target = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    features = torch.zeros((1, 1), dtype=torch.float32)
    identity_symmetry = np.array([[1.0, 0.0, 0.0, 0.0]])

    _pred, angular, _residual = diagnostics.prediction_metrics(
        _ZeroEncoder(), prediction, target, features, identity_symmetry
    )

    assert angular.dtype == np.float64
    np.testing.assert_allclose(angular, [0.01], atol=1e-6, rtol=0.0)


def test_decoder_diagnostic_uses_stable_angle_for_all_metric_and_parity_gates():
    source = Path(diagnostics.__file__).read_text(encoding="utf-8")

    assert "misorientation_fast" not in source
    assert source.count("symmetry_misorientation_degrees(") >= 3


def test_decoder_diagnostic_respects_the_attempt_specific_in_run_cap(monkeypatch):
    monkeypatch.setattr(diagnostics.time, "monotonic", lambda: 20.0)

    with pytest.raises(diagnostics.BudgetExpired, match="15-second in-run ceiling"):
        diagnostics.check_budget(0.0, "next condition", 15)


def test_attempt12_wrapper_preserves_the_full_condition_scope_and_budget():
    wrapper = Path(
        "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh"
    ).read_text(encoding="utf-8")

    assert "SESSION_BUDGET_SECONDS=1440" in wrapper
    assert "PYTHON_BUDGET_SECONDS=1380" in wrapper
    assert "--max-seconds \"$PYTHON_BUDGET_SECONDS\"" in wrapper
    assert "Refusing to reuse attempt-12 outputs" in wrapper
    assert "mark_reviewer_phase3_wrapper_status.py" in wrapper


def test_attempt12_launcher_starts_budget_before_any_preflight():
    launcher = Path(
        "scripts/launch_reviewer_phase3_decoder_attempt12_tmux.sh"
    ).read_text(encoding="utf-8")

    clock_start = launcher.index("start_epoch_ns=$(date +%s%N)")
    budget_record = launcher.index("reviewer_phase3_attempt_budget.py")
    change_directory = launcher.index('cd "$ROOT"')
    first_preflight = min(
        launcher.index("if tmux"),
        launcher.index("verify_reviewer_phase3a_clearance.py"),
    )
    assert clock_start < budget_record < change_directory < first_preflight
    assert "REVIEWER_SESSION_START_EPOCH_NS=$start_epoch_ns" in launcher
    assert "reviewer_phase3_attempt_budget.py" in launcher
    assert "--gpu 0 --expected-uuid \"$GPU_UUID\" --respect-visible-devices" in launcher


def test_attempt12_binds_and_rechecks_the_same_gpu_before_model_run():
    wrapper = Path(
        "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh"
    ).read_text(encoding="utf-8")
    runner = Path(diagnostics.__file__).read_text(encoding="utf-8")

    final_idle_check = wrapper.rindex("analysis/check_reviewer_phase3_gpu_idle.py")
    analysis_launch = wrapper.rindex("analysis/run_reviewer_phase3_decoder_diagnostics.py")
    assert final_idle_check < analysis_launch
    assert "--gpu 0 --expected-uuid \"$GPU_UUID\" --respect-visible-devices" in wrapper
    assert "--gpu 0 --gpu-uuid \"$GPU_UUID\"" in wrapper
    assert 'os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid' in runner
    assert 'kill -TERM "$python_pid"' not in wrapper
    assert 'kill -KILL "$python_pid"' not in wrapper


def test_launcher_and_wrapper_record_refusals_before_analysis():
    launcher = Path(
        "scripts/launch_reviewer_phase3_decoder_attempt12_tmux.sh"
    ).read_text(encoding="utf-8")
    wrapper = Path(
        "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh"
    ).read_text(encoding="utf-8")

    for source in (launcher, wrapper):
        assert "trap record_early_refusal EXIT" in source
        assert "--record-refusal" in source
    assert "analysis_handed_off=false" in launcher
    assert "analysis_started=false" in wrapper
    assert '"early_refusal_events"' in wrapper
    assert wrapper.index("--record-refusal") < wrapper.index("write_receipt ||")

    required_stages = (
        "initialize_attempt_clock",
        "initialize_refusal_log",
        "change_to_repo_root",
        "check_budget",
        "check_existing_tmux_session",
        "check_attempt_output_paths",
        "verify_phase3a_clearance",
        "verify_design_review",
        "verify_prelaunch_gpu_idle",
        "start_tmux_session",
        "verify_cuda_uuid_binding",
        "verify_persisted_budget",
        "timeout_smoke_test",
        "remaining_budget_check",
        "final_gpu_idle_check",
        "remaining_budget_check_after_gpu_preflight",
        "launch_analysis_process",
    )
    combined = launcher + wrapper
    assert all(f"refusal_stage={stage}" in combined for stage in required_stages)


def test_both_launch_stages_use_the_strict_review_gate():
    launcher = Path(
        "scripts/launch_reviewer_phase3_decoder_attempt12_tmux.sh"
    ).read_text(encoding="utf-8")
    wrapper = Path(
        "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh"
    ).read_text(encoding="utf-8")

    assert '"$PYTHON" analysis/reviewer_phase3_design_review_gate.py' in launcher
    assert '"$PYTHON" analysis/reviewer_phase3_design_review_gate.py' in wrapper


def test_runner_pid_marker_proves_whether_python_analysis_started(tmp_path):
    pid_path = tmp_path / "analysis.pid.json"

    diagnostics.write_pid_marker(pid_path)
    marker = json.loads(pid_path.read_text(encoding="utf-8"))

    assert marker["pid"] > 0
    assert marker["started_epoch_ns"] > 0
    with pytest.raises(FileExistsError):
        diagnostics.write_pid_marker(pid_path)
