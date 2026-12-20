#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
SOCKET="phase3_wrapper_probe"
SESSION="dictionary_preflight_attempt5"
IDENTITY="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
ARCHIVE="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz"
MANIFEST="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
LOG_FILE="/tmp/reviewer_phase3_dictionary_preflight_20261216_attempt5.log"
if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
if [[ -e "$IDENTITY" || -e "$ARCHIVE" || -e "$MANIFEST" || -e "$RECEIPT" || -e "$LOG_FILE" ]]; then
    printf 'Refusing to start: an attempt-5 preflight artifact already exists.\n' >&2
    exit 3
fi
session_start_epoch_ns=$(date +%s%N)
tmux -L "$SOCKET" new-session -d -s "$SESSION" "REVIEWER_SESSION_START_EPOCH_NS=$session_start_epoch_ns exec bash $ROOT/scripts/run_reviewer_phase3_dictionary_preflight.sh"
printf 'Started tmux session %s on socket %s at epoch ns %s.\n' "$SESSION" "$SOCKET" "$session_start_epoch_ns"
