#!/usr/bin/env bash
set -Eeuo pipefail
start_epoch_ns=$(date +%s%N)

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
SOCKET="phase3_wrapper_probe"
SESSION="decoder_diagnostics_attempt12"
GPU_UUID="GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12"
TEMP_CACHE="/tmp/reviewer_phase3_decoder_cache_20261217_attempt12"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_wrapper_receipt.json"
LOG_FILE="/tmp/reviewer_phase3_decoder_diagnostics_20261217_attempt12.log"
START_STATE="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_budget_start.json"
EVENTS="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_events.jsonl"
refusal_stage=initialize_attempt_clock
analysis_handed_off=false

record_early_refusal() {
    status=$?
    trap - EXIT
    if (( status != 0 )) && [[ "$analysis_handed_off" != true ]]; then
        "$PYTHON" "$ROOT/analysis/reviewer_phase3_attempt_budget.py" \
            --state "$START_STATE" --events "$EVENTS" --record-refusal \
            --stage "$refusal_stage" --exit-status "$status" >/dev/null || \
            printf 'Could not append launcher refusal record at stage %s.\n' "$refusal_stage" >&2
    fi
    exit "$status"
}
trap record_early_refusal EXIT

start_epoch_ns=$("$PYTHON" "$ROOT/analysis/reviewer_phase3_attempt_budget.py" \
    --state "$START_STATE" --attempt 12 --budget-seconds 1440 \
    --proposed-start-ns "$start_epoch_ns")
refusal_stage=initialize_refusal_log
"$PYTHON" "$ROOT/analysis/reviewer_phase3_attempt_budget.py" \
    --state "$START_STATE" --events "$EVENTS" --ensure-events
refusal_stage=change_to_repo_root
cd "$ROOT"
refusal_stage=check_budget
if (( $(date +%s%N) >= start_epoch_ns + 1440 * 1000000000 )); then
    printf 'Attempt-12 persisted time budget is exhausted; refusing to reset it.\n' >&2
    exit 4
fi

refusal_stage=check_existing_tmux_session
if tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
    printf 'Refusing to start: tmux session %s already exists.\n' "$SESSION" >&2
    exit 2
fi
refusal_stage=check_attempt_output_paths
if [[ -e "$OUT_DIR" || -e "$TEMP_CACHE" || -e "$RECEIPT" || -e "$LOG_FILE" ]]; then
    printf 'Refusing to reuse an attempt-12 output, cache, receipt, or log.\n' >&2
    exit 3
fi

refusal_stage=verify_phase3a_clearance
"$PYTHON" analysis/verify_reviewer_phase3a_clearance.py \
    --identity analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json \
    --archive analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz \
    --manifest analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json \
    --receipt analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json \
    --review Paper/reviews/phase3/completion_review_03a_attempt5.md >/dev/null
refusal_stage=verify_design_review
"$PYTHON" analysis/reviewer_phase3_design_review_gate.py \
    --review Paper/reviews/phase3/design_review_decoder_diagnostics_attempt12_rev4.md \
    --design Paper/reviews/phase3/decoder_diagnostics_attempt12_design_rev4.md >/dev/null
refusal_stage=verify_prelaunch_gpu_idle
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$PYTHON" analysis/check_reviewer_phase3_gpu_idle.py \
    --gpu 0 --expected-uuid "$GPU_UUID" --respect-visible-devices >/dev/null

refusal_stage=start_tmux_session
tmux -L "$SOCKET" new-session -d -s "$SESSION" \
    "cd $ROOT && export CUDA_VISIBLE_DEVICES=$GPU_UUID && REVIEWER_SESSION_START_EPOCH_NS=$start_epoch_ns exec bash $ROOT/scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh"
analysis_handed_off=true
refusal_stage=tmux_started
printf 'Started tmux session %s at epoch ns %s.\n' "$SESSION" "$start_epoch_ns"
