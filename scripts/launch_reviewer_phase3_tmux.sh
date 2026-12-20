#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
SOCKET="phase3_wrapper_probe"
SESSION="decoder_diagnostics_attempt4"
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261215_attempt4"
TEMP_CACHE="/tmp/reviewer_phase3_decoder_cache_20261215_attempt4"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261215_attempt4_wrapper_receipt.json"
LOG_FILE="/tmp/reviewer_phase3_decoder_diagnostics_20261215_attempt4.log"

if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
if [[ -e "$OUT_DIR" || -e "$TEMP_CACHE" || -e "$RECEIPT" || -e "$LOG_FILE" ]]; then
    printf 'Refusing to start: an attempt-4 output artifact already exists.\n' >&2
    exit 3
fi

session_start_epoch=$(date +%s)
tmux -L "$SOCKET" new-session -d -s "$SESSION" \
    "REVIEWER_SESSION_START_EPOCH=$session_start_epoch exec bash $ROOT/scripts/run_reviewer_phase3_in_tmux.sh"
printf 'Started tmux session %s on socket %s at epoch %s.\n' \
    "$SESSION" "$SOCKET" "$session_start_epoch"
