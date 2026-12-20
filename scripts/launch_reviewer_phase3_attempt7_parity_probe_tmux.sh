#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
SOCKET="phase3_wrapper_probe"
SESSION="fcc_parity_probe_attempt7"
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/saved_output_parity_probe_20261216_attempt7_receipt.json"
LOG="/tmp/reviewer_phase3_saved_output_parity_probe_20261216_attempt7.log"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
GPU_UUID="GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"
if [[ -n "${PROBE_TEST_MODE:-}" || -n "${PROBE_TEST_PYTHON:-}" || -n "${PROBE_TEST_OUTPUT:-}" || -n "${PROBE_TEST_RECEIPT:-}" || -n "${PROBE_TEST_LOG:-}" || -n "${PROBE_TEST_RUNNER_SCRIPT:-}" || -n "${PROBE_TEST_SESSION_LENGTH_SECONDS:-}" || -n "${PROBE_TEST_FINALIZER_DELAY_SECONDS:-}" ]]; then
    printf 'Refusing production launch while probe test overrides are set.\n' >&2
    exit 4
fi
if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
if [[ -e "$OUT_DIR" || -e "$RECEIPT" || -e "$LOG" ]]; then
    printf 'Refusing to overwrite an attempt-7 parity-probe artifact.\n' >&2
    exit 3
fi
timeout --signal=TERM --kill-after=1s 6s "$PYTHON" \
    analysis/check_reviewer_phase3_gpu_idle.py --gpu 1 --expected-uuid "$GPU_UUID"
start_ns=$(date +%s%N)
deadline_ns=$((start_ns + 480 * 1000000000))
tmux -L "$SOCKET" new-session -d -s "$SESSION" "cd $ROOT && env -u PROBE_TEST_MODE -u PROBE_TEST_PYTHON -u PROBE_TEST_OUTPUT -u PROBE_TEST_RECEIPT -u PROBE_TEST_LOG -u PROBE_TEST_RUNNER_SCRIPT -u PROBE_TEST_SESSION_LENGTH_SECONDS -u PROBE_TEST_FINALIZER_DELAY_SECONDS PROBE_SESSION_START_EPOCH_NS=$start_ns PROBE_SESSION_DEADLINE_EPOCH_NS=$deadline_ns bash $ROOT/scripts/run_reviewer_phase3_attempt7_parity_probe_tmux.sh"
printf 'Started %s on tmux socket %s at epoch ns %s with an eight-minute deadline.\n' "$SESSION" "$SOCKET" "$start_ns"
