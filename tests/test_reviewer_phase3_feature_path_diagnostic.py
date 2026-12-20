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

from analysis import run_reviewer_phase3_feature_path_diagnostic_attempt8 as feature_diagnostic
from analysis.run_reviewer_phase3_feature_path_diagnostic_attempt8 import (
    checked_flat_site_indices,
    flatten_raw_inference_input,
    interpret_feature_and_query_results,
    select_outlier_sites,
    selected_feature_rows,
    verify_design_review,
)

ROOT = Path(__file__).resolve().parents[1]
SUPERVISOR = ROOT / "analysis/supervise_reviewer_phase3_parity_probe.py"
WRAPPER = ROOT / "scripts/run_reviewer_phase3_feature_path_diagnostic_attempt8_tmux.sh"
LAUNCHER = ROOT / "scripts/launch_reviewer_phase3_feature_path_diagnostic_attempt8_tmux.sh"


def test_outlier_sites_are_derived_with_strict_frozen_threshold():
    sites = np.column_stack((np.arange(1024), np.arange(1024)))
    errors = np.zeros(1024)
    errors[[2, 17, 901]] = [0.020001, 0.03, 0.021]
    result = {
        "site_rc": sites.tolist(),
        "full_map_vs_saved_per_site_deg": errors.tolist(),
        "parity_tolerance_deg": 0.02,
    }
    assert select_outlier_sites(result) == [[2, 2], [17, 17], [901, 901]]


def test_inference_input_flattens_raw_quaternions_without_normalizing():
    raw = np.array(
        [
            [[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]],
            [[0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 5.0]],
        ],
        dtype=np.float32,
    )
    flattened, shape = flatten_raw_inference_input(raw, torch.device("cpu"))
    assert shape == (2, 2)
    assert torch.equal(flattened, torch.from_numpy(raw.reshape(-1, 4)))


def test_site_coordinates_map_to_expected_row_major_feature_rows():
    sites = np.array([[0, 3], [2, 1], [3, 0]], dtype=np.int64)
    indices = checked_flat_site_indices(sites, sites.copy(), 4, 4)
    features = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    selected = selected_feature_rows(features, sites, indices, 4, 4)
    assert indices.tolist() == [3, 9, 12]
    assert selected[:, 0].tolist() == [3.0, 9.0, 12.0]


def test_site_mapping_rejects_coordinate_order_or_bounds_mismatch():
    sites = np.array([[0, 0], [1, 1]], dtype=np.int64)
    with pytest.raises(AssertionError, match="coordinates"):
        checked_flat_site_indices(sites, sites[::-1].copy(), 2, 2)
    with pytest.raises(AssertionError, match="outside"):
        checked_flat_site_indices(sites, sites.copy(), 1, 2)


def test_feature_and_query_conclusions_are_separate():
    full = np.zeros(1024)
    query = np.zeros(1024)
    query[4] = 0.05
    result = interpret_feature_and_query_results(full, query)
    assert result == {
        "full_map_all_sites_pass": True,
        "selected_query_batching_effect_supported": True,
    }

    full[8] = 0.021
    result = interpret_feature_and_query_results(full, query)
    assert result["full_map_all_sites_pass"] is False
    assert result["selected_query_batching_effect_supported"] is False


def test_design_review_gate_requires_one_exact_uncontradicted_pass(tmp_path):
    accepted = tmp_path / "accepted.md"
    accepted.write_text("Review record\nVerdict: PASS\n", encoding="utf-8")
    assert verify_design_review(accepted)

    for content in (
        "Verdict: HOLD\n",
        "Verdict: PASS\nVerdict: HOLD\n",
        "## Verdict: PASS\n",
        "Verdict: PASS\n\nVerdict: PASS\n",
    ):
        rejected = tmp_path / "rejected.md"
        rejected.write_text(content, encoding="utf-8")
        with pytest.raises(RuntimeError, match="exactly one standalone"):
            verify_design_review(rejected)


def test_direct_runner_rejects_review_before_output_or_gpu_init(tmp_path, monkeypatch):
    review = tmp_path / "held.md"
    review.write_text("Verdict: HOLD\n", encoding="utf-8")
    monkeypatch.setattr(feature_diagnostic, "DESIGN_REVIEW", review)
    monkeypatch.setattr(
        feature_diagnostic,
        "check_gpu_idle",
        lambda *_args, **_kwargs: pytest.fail("GPU preflight must not run before design clearance"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: pytest.fail("CUDA must not be initialized before design clearance"),
    )
    output = tmp_path / "not-created" / "result.json"
    with pytest.raises(RuntimeError, match="exactly one standalone"):
        feature_diagnostic.run(SimpleNamespace(gpu=0, output=output))
    assert not output.parent.exists()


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


def test_supervisor_reaps_capped_runner_and_writes_receipt(tmp_path):
    runner = tmp_path / "slow_runner.py"
    runner.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
    output = tmp_path / "probe" / "result.json"
    receipt = tmp_path / "receipt.json"
    log = tmp_path / "probe.log"
    start = time.time_ns()
    deadline = start + 60 * 1_000_000_000
    proc = subprocess.run(
        [
            sys.executable,
            str(SUPERVISOR),
            "--start-epoch-ns",
            str(start),
            "--deadline-epoch-ns",
            str(deadline),
            "--output",
            str(output),
            "--receipt",
            str(receipt),
            "--log",
            str(log),
            "--runner-script",
            str(runner),
            "--test-only-session-length-seconds",
            "60",
            "--test-only-runner-cap-seconds",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 124
    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert record["runner_exit_status"] == 124
    assert record["runner_process_reaped"] is True
    assert record["runner_term_sent"] is True
    assert record["runner_kill_sent"] is False
    assert record["run_state_update_status"] == "checked"
    assert record["hash_errors"] == {}
    assert record["receipt_written_epoch_ns"] <= deadline
    assert not output.exists()
