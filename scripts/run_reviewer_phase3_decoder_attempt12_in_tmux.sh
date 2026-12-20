#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
GPU_UUID="GPU-abbb80f3-c2e3-2dda-f413-25b8d7a6d5dd"
SESSION_BUDGET_SECONDS=1440
PYTHON_BUDGET_SECONDS=1380
TERMINATION_AND_RECEIPT_RESERVE_SECONDS=30
START_NS=${REVIEWER_SESSION_START_EPOCH_NS:?launcher must timestamp before tmux startup}
DEADLINE_NS=$((START_NS + SESSION_BUDGET_SECONDS * 1000000000))
START_EPOCH=$((START_NS / 1000000000))
DEADLINE_EPOCH=$((DEADLINE_NS / 1000000000))
OUT_DIR="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12"
TEMP_CACHE="/tmp/reviewer_phase3_decoder_cache_20261217_attempt12"
RECEIPT="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_wrapper_receipt.json"
LOG_FILE="/tmp/reviewer_phase3_decoder_diagnostics_20261217_attempt12.log"
PY_PID_FILE="/tmp/reviewer_phase3_decoder_attempt12_python_pid.json"
IDENTITY="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
ARCHIVE="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz"
ROW_MANIFEST="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json"
PHASE3A_RECEIPT="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
PHASE3A_REVIEW="$ROOT/Paper/reviews/phase3/completion_review_03a_attempt5.md"
START_STATE="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_budget_start.json"
EVENTS="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261217_attempt12_events.jsonl"
DESIGN="$ROOT/Paper/reviews/phase3/decoder_diagnostics_attempt12_design_rev4.md"
DESIGN_REVIEW="$ROOT/Paper/reviews/phase3/design_review_decoder_diagnostics_attempt12_rev4.md"
SMOKE_PID_FILE="/tmp/reviewer_phase3_timeout_smoke_attempt12_${BASHPID}.pid"
SMOKE_LOG_FILE="/tmp/reviewer_phase3_timeout_smoke_attempt12_${BASHPID}.log"

session_start_epoch_ns=$START_NS
session_deadline_epoch_ns=$DEADLINE_NS
session_elapsed_seconds=0
smoke_status=not_run
smoke_child_pid=
smoke_child_gone=false
smoke_child_cleanup_required=false
python_timeout_seconds=0
timeout_pid=
python_pid=
python_exit_status=not_run
python_process_gone=false
python_cleanup_required=false
run_state_update_status=not_needed
gpu_idle_json=
analysis_started=false
analysis_process_started=false
refusal_stage=check_output_paths

record_early_refusal() {
    status=$?
    trap - EXIT
    if (( status != 0 )) && [[ "$analysis_started" != true ]]; then
        session_elapsed_seconds=$(( $(date +%s) - START_EPOCH ))
        "$PYTHON" "$ROOT/analysis/reviewer_phase3_attempt_budget.py" \
            --state "$START_STATE" --events "$EVENTS" --record-refusal \
            --stage "$refusal_stage" --exit-status "$status" >/dev/null || \
            printf 'Could not append wrapper refusal record at stage %s.\n' "$refusal_stage" >&2
        if [[ ! -e "$RECEIPT" ]]; then
            write_receipt || printf 'Could not write wrapper refusal receipt.\n' >&2
        fi
    fi
    exit "$status"
}
trap record_early_refusal EXIT

write_receipt() {
    RECEIPT_PATH="$RECEIPT" ROOT="$ROOT" \
    START_NS="$session_start_epoch_ns" DEADLINE_NS="$session_deadline_epoch_ns" \
    ELAPSED="$session_elapsed_seconds" SMOKE_STATUS="$smoke_status" \
    SMOKE_PID="$smoke_child_pid" SMOKE_GONE="$smoke_child_gone" \
    SMOKE_CLEANUP="$smoke_child_cleanup_required" \
    PY_TIMEOUT="$python_timeout_seconds" TIMEOUT_PID="$timeout_pid" \
    PY_PID="$python_pid" PY_EXIT="$python_exit_status" \
    PY_PID_FILE="$PY_PID_FILE" \
    PY_STARTED="$analysis_process_started" \
    PY_GONE="$python_process_gone" PY_CLEANUP="$python_cleanup_required" \
    STATE_UPDATE="$run_state_update_status" GPU_UUID="$GPU_UUID" \
    GPU_IDLE_JSON="$gpu_idle_json" \
    DESIGN="$DESIGN" DESIGN_REVIEW="$DESIGN_REVIEW" START_STATE="$START_STATE" EVENTS="$EVENTS" \
    IDENTITY="$IDENTITY" ARCHIVE="$ARCHIVE" ROW_MANIFEST="$ROW_MANIFEST" \
    PHASE3A_RECEIPT="$PHASE3A_RECEIPT" PHASE3A_REVIEW="$PHASE3A_REVIEW" \
    "$PYTHON" - <<'PY'
import hashlib, json, os, time
from pathlib import Path
root = Path(os.environ["ROOT"])
sources = (
    "scripts/launch_reviewer_phase3_decoder_attempt12_tmux.sh",
    "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh",
    "analysis/run_reviewer_phase3_decoder_diagnostics.py",
    "analysis/reviewer_phase3_stable_angle.py",
    "analysis/reviewer_phase3_attempt_budget.py",
    "analysis/reviewer_phase3_design_review_gate.py",
    "analysis/verify_reviewer_phase3a_clearance.py",
    "analysis/check_reviewer_phase3_gpu_idle.py",
    "analysis/mark_reviewer_phase3_wrapper_status.py",
    "tests/test_reviewer_phase3_decoder_stable_angles_attempt12.py",
    "tests/test_reviewer_phase3_attempt_budget.py",
    "tests/test_reviewer_phase3_design_review_gate.py",
    "Paper/reviewer_revision_plan.md",
)
inputs = {
    "design": Path(os.environ["DESIGN"]),
    "design_review": Path(os.environ["DESIGN_REVIEW"]),
    "budget_start": Path(os.environ["START_STATE"]),
    "early_refusal_events": Path(os.environ["EVENTS"]),
    "runtime_identity": Path(os.environ["IDENTITY"]),
    "row_archive": Path(os.environ["ARCHIVE"]),
    "row_manifest": Path(os.environ["ROW_MANIFEST"]),
    "phase3a_receipt": Path(os.environ["PHASE3A_RECEIPT"]),
    "phase3a_review": Path(os.environ["PHASE3A_REVIEW"]),
}
pid_file = Path(os.environ["PY_PID_FILE"])
if pid_file.is_file():
    inputs["analysis_python_pid_file"] = pid_file
payload = {
    "attempt": 12,
    "session_start_epoch_ns": int(os.environ["START_NS"]),
    "session_deadline_epoch_ns": int(os.environ["DEADLINE_NS"]),
    "session_elapsed_seconds_at_receipt": int(os.environ["ELAPSED"]),
    "session_budget_seconds": 1440,
    "python_budget_seconds": int(os.environ["PY_TIMEOUT"]),
    "timeout_smoke_exit_status": os.environ["SMOKE_STATUS"],
    "timeout_smoke_child_pid": os.environ["SMOKE_PID"],
    "timeout_smoke_child_gone": os.environ["SMOKE_GONE"] == "true",
    "timeout_smoke_child_cleanup_required": os.environ["SMOKE_CLEANUP"] == "true",
    "timeout_process_pid": os.environ["TIMEOUT_PID"],
    "analysis_python_pid": os.environ["PY_PID"],
    "analysis_python_started": os.environ["PY_STARTED"] == "true",
    "analysis_python_pid_file": str(pid_file),
    "analysis_python_exit_status": os.environ["PY_EXIT"],
    "analysis_python_process_gone": os.environ["PY_GONE"] == "true",
    "analysis_python_cleanup_required": os.environ["PY_CLEANUP"] == "true",
    "run_state_update_status": os.environ["STATE_UPDATE"],
    "cuda_logical_device": 0,
    "gpu_uuid": os.environ["GPU_UUID"],
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "gpu_idle_preflight": json.loads(os.environ["GPU_IDLE_JSON"]) if os.environ["GPU_IDLE_JSON"] else None,
    "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources},
    "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()},
    "receipt_written_epoch_ns": time.time_ns(),
}
path = Path(os.environ["RECEIPT_PATH"])
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}

if [[ -e "$OUT_DIR" || -e "$TEMP_CACHE" || -e "$RECEIPT" || -e "$LOG_FILE" || -e "$PY_PID_FILE" ]]; then
    printf 'Refusing to reuse attempt-12 outputs.\n' >&2
    exit 2
fi
refusal_stage=verify_cuda_uuid_binding
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "$GPU_UUID" ]]; then
    printf 'CUDA_VISIBLE_DEVICES is not restricted to the reviewed GPU UUID.\n' >&2
    exit 2
fi
refusal_stage=verify_persisted_budget
"$PYTHON" - "$START_STATE" "$START_NS" "$DEADLINE_NS" <<'PY'
import json, sys
from pathlib import Path
state = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if int(state.get("start_epoch_ns", -1)) != int(sys.argv[2]):
    raise SystemExit("Wrapper start timestamp differs from the persisted attempt record")
if int(state.get("deadline_epoch_ns", -1)) != int(sys.argv[3]):
    raise SystemExit("Wrapper deadline differs from the persisted attempt record")
PY

refusal_stage=verify_phase3a_clearance
"$PYTHON" analysis/verify_reviewer_phase3a_clearance.py \
    --identity "$IDENTITY" --archive "$ARCHIVE" --manifest "$ROW_MANIFEST" \
    --receipt "$PHASE3A_RECEIPT" --review "$PHASE3A_REVIEW" >/dev/null

refusal_stage=timeout_smoke_test
set +e
timeout --signal=TERM --kill-after=2s 2s env PID_FILE="$SMOKE_PID_FILE" \
    "$PYTHON" -c 'import os,time; open(os.environ["PID_FILE"],"w").write(str(os.getpid())); time.sleep(30)' \
    >"$SMOKE_LOG_FILE" 2>&1
smoke_status=$?
set -e
[[ -s "$SMOKE_PID_FILE" ]] && smoke_child_pid=$(<"$SMOKE_PID_FILE")
if [[ "$smoke_status" == "124" && -n "$smoke_child_pid" && ! -e "/proc/$smoke_child_pid" ]]; then
    smoke_child_gone=true
else
    if [[ -n "$smoke_child_pid" && -e "/proc/$smoke_child_pid" ]]; then
        smoke_child_cleanup_required=true
        kill -TERM "$smoke_child_pid" 2>/dev/null || true
        sleep 0.2
        kill -KILL "$smoke_child_pid" 2>/dev/null || true
    fi
    exit 3
fi

refusal_stage=verify_design_review
"$PYTHON" analysis/reviewer_phase3_design_review_gate.py \
    --review "$DESIGN_REVIEW" --design "$DESIGN" >/dev/null

now_ns=$(date +%s%N)
if (( DEADLINE_NS - now_ns <= TERMINATION_AND_RECEIPT_RESERVE_SECONDS * 1000000000 )); then
    refusal_stage=remaining_budget_check
    exit 4
fi
refusal_stage=final_gpu_idle_check
gpu_idle_json=$("$PYTHON" analysis/check_reviewer_phase3_gpu_idle.py \
    --gpu 0 --expected-uuid "$GPU_UUID" --respect-visible-devices)
now_ns=$(date +%s%N)
remaining_ns=$((DEADLINE_NS - now_ns))
python_timeout_seconds=$((remaining_ns / 1000000000 - TERMINATION_AND_RECEIPT_RESERVE_SECONDS))
if (( python_timeout_seconds > PYTHON_BUDGET_SECONDS )); then
    python_timeout_seconds=$PYTHON_BUDGET_SECONDS
fi
if (( python_timeout_seconds <= 0 )); then
    refusal_stage=remaining_budget_check_after_gpu_preflight
    exit 4
fi

refusal_stage=launch_analysis_process
timeout --signal=TERM --kill-after=5s "${python_timeout_seconds}s" \
    "$PYTHON" analysis/run_reviewer_phase3_decoder_diagnostics.py \
    --gpu 0 --gpu-uuid "$GPU_UUID" --max-seconds "$PYTHON_BUDGET_SECONDS" \
    --pid-file "$PY_PID_FILE" \
    --out-dir "$OUT_DIR" --temp-cache "$TEMP_CACHE" \
    --runtime-identity "$IDENTITY" --row-archive "$ARCHIVE" \
    --row-manifest "$ROW_MANIFEST" --phase3a-receipt "$PHASE3A_RECEIPT" \
    --phase3a-review "$PHASE3A_REVIEW" >"$LOG_FILE" 2>&1 &
timeout_pid=$!
for _ in $(seq 1 50); do
    python_pid=$(pgrep -P "$timeout_pid" || true)
    [[ -n "$python_pid" ]] && break
    sleep 0.1
done
if [[ -z "$python_pid" && -s "$PY_PID_FILE" ]]; then
    python_pid=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$PY_PID_FILE")
fi
if [[ -n "$python_pid" ]]; then
    analysis_started=true
    analysis_process_started=true
    refusal_stage=analysis_running
fi
if [[ -s "$PY_PID_FILE" ]]; then
    analysis_started=true
    analysis_process_started=true
    refusal_stage=analysis_running
fi
set +e
wait "$timeout_pid"
python_exit_status=$?
set -e
if [[ -s "$PY_PID_FILE" ]]; then
    analysis_started=true
    analysis_process_started=true
    if [[ -z "$python_pid" ]]; then
        python_pid=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$PY_PID_FILE")
    fi
fi
if [[ -n "$python_pid" && -e "/proc/$python_pid" ]]; then
    python_cleanup_required=true
else
    python_process_gone=true
fi
session_elapsed_seconds=$(( $(date +%s) - START_EPOCH ))
if [[ -d "$OUT_DIR" ]]; then
    set +e
    "$PYTHON" analysis/mark_reviewer_phase3_wrapper_status.py \
        --out-dir "$OUT_DIR" --exit-status "$python_exit_status"
    status=$?
    set -e
    run_state_update_status=checked
    [[ "$status" == "0" ]] || run_state_update_status=failed
fi
write_receipt
receipt_mtime_ns=$("$PYTHON" -c 'import os,sys; print(os.stat(sys.argv[1]).st_mtime_ns)' "$RECEIPT")
if [[ "$python_process_gone" != "true" || "$python_cleanup_required" == "true" || \
      "$run_state_update_status" == "failed" || "$receipt_mtime_ns" -gt "$DEADLINE_NS" ]]; then
    printf 'Process cleanup, state update, or deadline check failed.\n' >&2
    exit 5
fi
exit "$python_exit_status"
