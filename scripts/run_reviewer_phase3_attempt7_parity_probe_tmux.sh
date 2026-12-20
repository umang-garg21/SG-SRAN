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
    TEST_SESSION_LENGTH="${PROBE_TEST_SESSION_LENGTH_SECONDS:?PROBE_TEST_SESSION_LENGTH_SECONDS is required in wrapper test mode}"
    TEST_FINALIZER_DELAY="${PROBE_TEST_FINALIZER_DELAY_SECONDS:-0}"
elif [[ -n "$TEST_MODE" || -n "${PROBE_TEST_PYTHON:-}" || -n "${PROBE_TEST_OUTPUT:-}" || -n "${PROBE_TEST_RECEIPT:-}" || -n "${PROBE_TEST_LOG:-}" || -n "${PROBE_TEST_RUNNER_SCRIPT:-}" || -n "${PROBE_TEST_SESSION_LENGTH_SECONDS:-}" || -n "${PROBE_TEST_FINALIZER_DELAY_SECONDS:-}" ]]; then
    printf 'Probe test overrides require PROBE_TEST_MODE=1.\n' >&2
    exit 5
else
    PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
    OUTPUT="$ROOT/analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7/result.json"
    RECEIPT="$ROOT/analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7_receipt.json"
    LOG="/tmp/reviewer_phase3_saved_output_parity_probe_20261216_attempt7.log"
    RUNNER_SCRIPT="$ROOT/analysis/run_reviewer_phase3_attempt7_parity_probe.py"
    TEST_SESSION_LENGTH=480
    TEST_FINALIZER_DELAY=0
fi

if (( OUTER_KILL_AFTER_SECONDS + MIN_DEADLINE_MARGIN_SECONDS > FINALIZATION_RESERVE_SECONDS )); then
    printf 'Outer timeout leaves too little time before the probe deadline.\n' >&2
    exit 5
fi

now_ns=$(date +%s%N)
remaining_seconds=$(((PROBE_SESSION_DEADLINE_EPOCH_NS - now_ns) / 1000000000))
outer_timeout_seconds=$((remaining_seconds - FINALIZATION_RESERVE_SECONDS))
if (( outer_timeout_seconds <= 0 )); then
    printf 'Parity-probe deadline leaves no time for the bounded finalizer.\n' >&2
    exit 5
fi

supervisor_args=(
    --start-epoch-ns "$PROBE_SESSION_START_EPOCH_NS"
    --deadline-epoch-ns "$PROBE_SESSION_DEADLINE_EPOCH_NS"
    --output "$OUTPUT"
    --receipt "$RECEIPT"
    --log "$LOG"
)
if [[ "$TEST_MODE" == "1" ]]; then
    supervisor_args+=(
        --runner-script "$RUNNER_SCRIPT"
        --test-only-session-length-seconds "$TEST_SESSION_LENGTH"
        --test-only-finalizer-delay-seconds "$TEST_FINALIZER_DELAY"
    )
fi

exec timeout --signal=TERM --kill-after="${OUTER_KILL_AFTER_SECONDS}s" "${outer_timeout_seconds}s" \
    env CUDA_VISIBLE_DEVICES=GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd \
    "$PYTHON" "$ROOT/analysis/supervise_reviewer_phase3_parity_probe.py" \
    "${supervisor_args[@]}"
