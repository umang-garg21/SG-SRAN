#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
SOCKET="phase3_wrapper_probe"
SESSION="fcc_hook_control_stable_angle_attempt10"
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/hook_control_stable_angle_20261217_attempt10_receipt.json"
LOG="/tmp/reviewer_phase3_hook_control_stable_angle_20261217_attempt10.log"
DESIGN_REVIEW="$ROOT/Paper/reviews/phase3/design_review_hook_control_stable_angle_attempt10_rev2_independent_review.md"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
GPU_UUID="GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"

if [[ -n "${PROBE_TEST_MODE:-}" || -n "${PROBE_TEST_PYTHON:-}" || -n "${PROBE_TEST_OUTPUT:-}" || -n "${PROBE_TEST_RECEIPT:-}" || -n "${PROBE_TEST_LOG:-}" || -n "${PROBE_TEST_RUNNER_SCRIPT:-}" || -n "${PROBE_TEST_DESIGN_REVIEW:-}" || -n "${PROBE_TEST_SESSION_LENGTH_SECONDS:-}" || -n "${PROBE_TEST_RUNNER_CAP_SECONDS:-}" ]]; then
    printf 'Refusing production launch while diagnostic test overrides are set.\n' >&2
    exit 4
fi
if ! "$PYTHON" -c "import sys; from pathlib import Path; sys.path.insert(0, '$ROOT'); from analysis.run_reviewer_phase3_hook_control_stable_angle_attempt10 import verify_design_review; verify_design_review(Path('$DESIGN_REVIEW'))"; then
    printf 'Independent design review has not cleared this attempt.\n' >&2
    exit 5
fi
if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
if [[ -e "$OUT_DIR" || -e "$RECEIPT" || -e "$LOG" ]]; then
    printf 'Refusing to overwrite attempt-10 stable-angle artifacts.\n' >&2
    exit 3
fi
timeout --signal=TERM --kill-after=1s 6s "$PYTHON" \
    analysis/check_reviewer_phase3_gpu_idle.py --gpu 1 --expected-uuid "$GPU_UUID"
start_ns=$(date +%s%N)
deadline_ns=$((start_ns + 240 * 1000000000))
tmux -L "$SOCKET" new-session -d -s "$SESSION" "cd $ROOT && env -u PROBE_TEST_MODE -u PROBE_TEST_PYTHON -u PROBE_TEST_OUTPUT -u PROBE_TEST_RECEIPT -u PROBE_TEST_LOG -u PROBE_TEST_RUNNER_SCRIPT -u PROBE_TEST_DESIGN_REVIEW -u PROBE_TEST_SESSION_LENGTH_SECONDS -u PROBE_TEST_RUNNER_CAP_SECONDS PROBE_SESSION_START_EPOCH_NS=$start_ns PROBE_SESSION_DEADLINE_EPOCH_NS=$deadline_ns bash $ROOT/scripts/run_reviewer_phase3_hook_control_stable_angle_attempt10_tmux.sh"
printf 'Started %s on tmux socket %s with a four-minute deadline.\n' "$SESSION" "$SOCKET"
