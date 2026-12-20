#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
SOCKET="phase3_wrapper_probe"
SESSION="decoder_diagnostics_attempt5"
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt5"
TEMP_CACHE="/tmp/reviewer_phase3_decoder_cache_20261216_attempt5"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt5_wrapper_receipt.json"
LOG_FILE="/tmp/reviewer_phase3_decoder_diagnostics_20261216_attempt5.log"
IDENTITY="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
ARCHIVE="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz"
MANIFEST="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json"
PREFLIGHT_RECEIPT="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
PHASE3A_REVIEW="$ROOT/Paper/reviews/phase3/completion_review_03a_attempt5.md"
if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
if [[ -e "$OUT_DIR" || -e "$TEMP_CACHE" || -e "$RECEIPT" || -e "$LOG_FILE" ]]; then
    printf 'Refusing to start: an attempt-5 diagnostic artifact already exists.\n' >&2
    exit 3
fi
if [[ ! -f "$IDENTITY" || ! -f "$ARCHIVE" || ! -f "$MANIFEST" || ! -f "$PREFLIGHT_RECEIPT" || ! -f "$PHASE3A_REVIEW" ]]; then
    printf 'Phase 3A identity, archive, manifest, receipt, and independent PASS review are required before Phase 3B.\n' >&2
    exit 4
fi
session_start_epoch_ns=$(date +%s%N)
tmux -L "$SOCKET" new-session -d -s "$SESSION" "cd $ROOT && /data/home/umang/miniconda3/envs/material/bin/python analysis/verify_reviewer_phase3a_clearance.py --identity $IDENTITY --archive $ARCHIVE --manifest $MANIFEST --receipt $PREFLIGHT_RECEIPT --review $PHASE3A_REVIEW >/dev/null && REVIEWER_SESSION_START_EPOCH_NS=$session_start_epoch_ns exec bash $ROOT/scripts/run_reviewer_phase3_attempt5_in_tmux.sh"
printf 'Started tmux session %s on socket %s at epoch ns %s.\n' "$SESSION" "$SOCKET" "$session_start_epoch_ns"
