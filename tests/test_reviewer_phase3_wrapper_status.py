import json
import subprocess
import sys
from pathlib import Path

from analysis.mark_reviewer_phase3_wrapper_status import mark_wrapper_status
from analysis.verify_reviewer_phase3a_clearance import verify_plan_revision


def test_timeout_marks_incomplete_and_preserves_partial_streams(tmp_path):
    stream = tmp_path / "fcc_metric_rows.jsonl"
    stream.write_text('{"sample_id":0}\n', encoding="utf-8")
    state_path = tmp_path / "run_state.json"
    state_path.write_text(
        json.dumps(
            {
                "status": "running",
                "partial_streams": {"metric_rows": str(stream)},
                "materials": {"FCC": {"current_condition": "K2_full"}},
            }
        ),
        encoding="utf-8",
    )

    result = mark_wrapper_status(tmp_path, 124)

    assert result["status"] == "timed_out"
    assert result["partial_streams"]["metric_rows"] == str(stream)
    assert state_path.exists()
    assert stream.read_text(encoding="utf-8") == '{"sample_id":0}\n'


def test_nonzero_exit_marks_failed(tmp_path):
    (tmp_path / "run_state.json").write_text('{"status":"running"}', encoding="utf-8")

    result = mark_wrapper_status(tmp_path, 2)

    assert result["status"] == "failed"
    assert "status 2" in result["stop_reason"]


def test_existing_terminal_status_is_preserved(tmp_path):
    (tmp_path / "run_state.json").write_text(
        '{"status":"stopped_at_gpu_work_cap","stop_reason":"internal cap"}',
        encoding="utf-8",
    )

    result = mark_wrapper_status(tmp_path, 0)

    assert result["status"] == "stopped_at_gpu_work_cap"
    assert result["stop_reason"] == "internal cap"


def test_missing_runner_state_records_timeout_and_partial_jsonl(tmp_path):
    (tmp_path / "hcp_stage_profile_rows.jsonl").write_text("{}\n", encoding="utf-8")

    result = mark_wrapper_status(tmp_path, 124)
    plan_identity = verify_plan_revision(
        Path(__file__).resolve().parents[1] / "Paper/reviewer_revision_plan.md"
    )

    assert result["status"] == "timed_out"
    assert result["partial_streams"] == ["hcp_stage_profile_rows.jsonl"]
    assert result["plan_revision"] == plan_identity["revision"] == "2.19"
    assert result["plan_sha256"] == plan_identity["sha256"]


def test_wrapper_status_rejects_run_state_from_a_different_plan(tmp_path):
    (tmp_path / "run_state.json").write_text(
        '{"status":"running","plan_revision":"2.13","plan_sha256":"stale"}',
        encoding="utf-8",
    )

    try:
        mark_wrapper_status(tmp_path, 124)
    except AssertionError as exc:
        assert "different reviewer plan revision" in str(exc)
    else:
        raise AssertionError("stale run-state provenance was accepted")


def test_wrapper_status_cli_runs_from_repo_root(tmp_path):
    root = Path(__file__).resolve().parents[1]
    state_path = tmp_path / "run_state.json"
    state_path.write_text('{"status":"failed"}', encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "analysis/mark_reviewer_phase3_wrapper_status.py",
            "--out-dir",
            str(tmp_path),
            "--exit-status",
            "1",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["wrapper_exit_status"] == 1


def test_completed_probe_keeps_terminal_status_and_records_wrapper_exit(tmp_path):
    (tmp_path / "run_state.json").write_text(
        '{"status":"completed_probe","result_sha256":"frozen"}',
        encoding="utf-8",
    )

    result = mark_wrapper_status(tmp_path, 0)

    assert result["status"] == "completed_probe"
    assert result["result_sha256"] == "frozen"
    assert result["wrapper_exit_status"] == 0
    assert result["wrapper_observed_epoch_ns"] > 0
