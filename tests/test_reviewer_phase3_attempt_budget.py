import json

import pytest

from analysis.reviewer_phase3_attempt_budget import (
    persist_or_reuse_budget_start,
    record_attempt_refusal,
)


def test_budget_start_is_persisted_and_reused_without_reset(tmp_path):
    state_path = tmp_path / "attempt12_budget.json"

    first = persist_or_reuse_budget_start(
        state_path, attempt=12, budget_seconds=1440, proposed_start_ns=100
    )
    saved_bytes = state_path.read_bytes()
    retry = persist_or_reuse_budget_start(
        state_path, attempt=12, budget_seconds=1440, proposed_start_ns=200
    )

    assert first["start_epoch_ns"] == 100
    assert retry == first
    assert state_path.read_bytes() == saved_bytes


@pytest.mark.parametrize(
    "stored,attempt,budget",
    [
        ({"attempt": 11, "budget_seconds": 1440, "start_epoch_ns": 10, "deadline_epoch_ns": 1440000000010}, 12, 1440),
        ({"attempt": 12, "budget_seconds": 1500, "start_epoch_ns": 10, "deadline_epoch_ns": 1500000000010}, 12, 1440),
        ({"attempt": 12, "budget_seconds": 1440, "start_epoch_ns": 10, "deadline_epoch_ns": 11}, 12, 1440),
    ],
)
def test_budget_start_refuses_inconsistent_existing_record(tmp_path, stored, attempt, budget):
    state_path = tmp_path / "attempt_budget.json"
    state_path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises((ValueError, KeyError)):
        persist_or_reuse_budget_start(
            state_path, attempt=attempt, budget_seconds=budget, proposed_start_ns=999
        )


def test_early_refusal_is_durably_appended_with_fixed_clock_and_elapsed_time(tmp_path):
    state_path = tmp_path / "attempt_budget.json"
    events_path = tmp_path / "attempt_events.jsonl"
    persist_or_reuse_budget_start(
        state_path, attempt=12, budget_seconds=1440, proposed_start_ns=100
    )

    first = record_attempt_refusal(
        state_path,
        events_path,
        stage="gpu_idle_preflight",
        exit_status=9,
        event_time_ns=125,
    )
    second = record_attempt_refusal(
        state_path,
        events_path,
        stage="launcher_retry",
        exit_status=2,
        event_time_ns=150,
    )
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]

    assert first["elapsed_ns"] == 25
    assert second["elapsed_ns"] == 50
    assert len(rows) == 2
    assert all(row["analysis_started"] is False for row in rows)
    assert all(row["deadline_epoch_ns"] == 1440000000100 for row in rows)
    assert rows[0]["stage"] == "gpu_idle_preflight"
    assert rows[1]["stage"] == "launcher_retry"


def test_refusal_record_rejects_a_claim_that_analysis_started(tmp_path):
    state_path = tmp_path / "attempt_budget.json"
    events_path = tmp_path / "attempt_events.jsonl"
    persist_or_reuse_budget_start(
        state_path, attempt=12, budget_seconds=1440, proposed_start_ns=100
    )

    with pytest.raises(ValueError, match="only for exits before analysis starts"):
        record_attempt_refusal(
            state_path,
            events_path,
            stage="analysis",
            exit_status=0,
            analysis_started=True,
        )


@pytest.mark.parametrize(
    "stage",
    [
        "initialize_attempt_clock",
        "initialize_refusal_log",
        "check_budget",
        "check_existing_tmux_session",
        "check_attempt_output_paths",
        "verify_phase3a_clearance",
        "verify_design_review",
        "verify_prelaunch_gpu_idle",
        "change_to_repo_root",
        "start_tmux_session",
        "verify_cuda_uuid_binding",
        "verify_persisted_budget",
        "timeout_smoke_test",
        "remaining_budget_check",
        "final_gpu_idle_check",
        "remaining_budget_check_after_gpu_preflight",
        "launch_analysis_process",
    ],
)
def test_all_early_refusal_stages_are_recordable(tmp_path, stage):
    state_path = tmp_path / "attempt_budget.json"
    events_path = tmp_path / "attempt_events.jsonl"
    persist_or_reuse_budget_start(
        state_path, attempt=12, budget_seconds=1440, proposed_start_ns=100
    )

    record = record_attempt_refusal(
        state_path,
        events_path,
        stage=stage,
        exit_status=7,
        event_time_ns=125,
    )

    assert record["stage"] == stage
    assert record["exit_status"] == 7
    assert record["analysis_started"] is False
    assert record["elapsed_ns"] == 25
