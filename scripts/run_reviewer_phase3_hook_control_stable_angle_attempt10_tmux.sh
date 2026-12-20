#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
FINALIZATION_RESERVE_SECONDS=60
OUTER_KILL_AFTER_SECONDS=50
MIN_DEADLINE_MARGIN_SECONDS=10

TEST_MODE="${PROBE_TEST_MODE:-}"
if [[ "$TEST_MODE" == "1" ]]; then
    PYTHON="${PROBE_TEST_PYTHON:?PROBE_TEST_PYTHON is required in wrapper test mode}"
    OUTPUT="${PROBE_TEST_OUTPUT:?PROBE_TEST_OUTPUT is required in wrapper test mode}"
    RECEIPT="${PROBE_TEST_RECEIPT:?PROBE_TEST_RECEIPT is required in wrapper test mode}"
    LOG="${PROBE_TEST_LOG:?PROBE_TEST_LOG is required in wrapper test mode}"
    RUNNER_SCRIPT="${PROBE_TEST_RUNNER_SCRIPT:?PROBE_TEST_RUNNER_SCRIPT is required in wrapper test mode}"
    DESIGN_REVIEW="${PROBE_TEST_DESIGN_REVIEW:?PROBE_TEST_DESIGN_REVIEW is required in wrapper test mode}"
    SESSION_LENGTH="${PROBE_TEST_SESSION_LENGTH_SECONDS:?PROBE_TEST_SESSION_LENGTH_SECONDS is required in wrapper test mode}"
    RUNNER_CAP="${PROBE_TEST_RUNNER_CAP_SECONDS:-150}"
else
    if [[ -n "$TEST_MODE" || -n "${PROBE_TEST_PYTHON:-}" || -n "${PROBE_TEST_OUTPUT:-}" || -n "${PROBE_TEST_RECEIPT:-}" || -n "${PROBE_TEST_LOG:-}" || -n "${PROBE_TEST_RUNNER_SCRIPT:-}" || -n "${PROBE_TEST_DESIGN_REVIEW:-}" || -n "${PROBE_TEST_SESSION_LENGTH_SECONDS:-}" || -n "${PROBE_TEST_RUNNER_CAP_SECONDS:-}" ]]; then
        printf 'Diagnostic test overrides require PROBE_TEST_MODE=1.\n' >&2
        exit 5
    fi
    PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
    OUTPUT="$ROOT/analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10/result.json"
    RECEIPT="$ROOT/analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10_receipt.json"
    LOG="/tmp/reviewer_phase3_hook_control_stable_angle_20261217_attempt10.log"
    RUNNER_SCRIPT="$ROOT/analysis/run_reviewer_phase3_hook_control_stable_angle_attempt10.py"
    DESIGN_REVIEW="$ROOT/Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev2_independent_review.md"
    SESSION_LENGTH=240
    RUNNER_CAP=150
fi

if ! "$PYTHON" -c "import sys; from pathlib import Path; sys.path.insert(0, '$ROOT'); from analysis.run_reviewer_phase3_hook_control_stable_angle_attempt10 import verify_design_review; verify_design_review(Path('$DESIGN_REVIEW'))"; then
    printf 'Independent design review has not cleared this attempt.\n' >&2
    exit 6
fi

if (( OUTER_KILL_AFTER_SECONDS + MIN_DEADLINE_MARGIN_SECONDS > FINALIZATION_RESERVE_SECONDS )); then
    printf 'Outer timeout leaves too little time for bounded finalization.\n' >&2
    exit 5
fi
now_ns=$(date +%s%N)
remaining_seconds=$(((PROBE_SESSION_DEADLINE_EPOCH_NS - now_ns) / 1000000000))
outer_timeout_seconds=$((remaining_seconds - FINALIZATION_RESERVE_SECONDS))
if (( outer_timeout_seconds <= 0 )); then
    printf 'Diagnostic deadline leaves no time for receipt finalization.\n' >&2
    exit 5
fi

supervisor_args=(
    --start-epoch-ns "$PROBE_SESSION_START_EPOCH_NS"
    --deadline-epoch-ns "$PROBE_SESSION_DEADLINE_EPOCH_NS"
    --output "$OUTPUT"
    --receipt "$RECEIPT"
    --log "$LOG"
    --runner-script "$RUNNER_SCRIPT"
    --test-only-session-length-seconds "$SESSION_LENGTH"
    --test-only-runner-cap-seconds "$RUNNER_CAP"
)
exec timeout --signal=TERM --kill-after="${OUTER_KILL_AFTER_SECONDS}s" "${outer_timeout_seconds}s" \
    env CUDA_VISIBLE_DEVICES=GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd \
    "$PYTHON" "$ROOT/analysis/supervise_reviewer_phase3_parity_probe.py" \
    "${supervisor_args[@]}"
