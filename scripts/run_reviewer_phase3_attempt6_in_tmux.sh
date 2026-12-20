#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
SESSION_BUDGET_SECONDS=$((45 * 60))
PYTHON_BUDGET_SECONDS=$((44 * 60 + 30))
TERMINATION_AND_RECEIPT_RESERVE_SECONDS=30
session_start_epoch_ns=$REVIEWER_SESSION_START_EPOCH_NS
session_start_epoch=$((session_start_epoch_ns / 1000000000))
session_start_local=$(date -d "@$session_start_epoch" --iso-8601=seconds)
session_deadline_epoch_ns=$((session_start_epoch_ns + SESSION_BUDGET_SECONDS * 1000000000))
session_deadline_epoch=$((session_deadline_epoch_ns / 1000000000))
cd "$ROOT"
out_dir="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt6"
temp_cache="/tmp/reviewer_phase3_decoder_cache_20261216_attempt6"
receipt="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt6_wrapper_receipt.json"
log_file="/tmp/reviewer_phase3_decoder_diagnostics_20261216_attempt6.log"
identity="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
archive="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz"
row_manifest="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json"
phase3a_review="$ROOT/Paper/reviews/phase3/completion_review_03a_attempt5.md"
phase3a_receipt="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
smoke_pid_file="/tmp/reviewer_phase3_timeout_smoke_$BASHPID.pid"
smoke_log_file="/tmp/reviewer_phase3_timeout_smoke_$BASHPID.log"
session_elapsed_seconds=0
smoke_status=not_run
smoke_child_pid=""
smoke_child_gone=false
smoke_child_cleanup_required=false
python_timeout_seconds=0
timeout_pid=""
python_pid=""
python_exit_status=not_run
python_process_gone=false
python_cleanup_required=false
run_state_update_status=not_needed

write_receipt() {
    RECEIPT_PATH="$receipt" SESSION_START_EPOCH="$session_start_epoch" SESSION_DEADLINE_EPOCH="$session_deadline_epoch" SESSION_START_EPOCH_NS="$session_start_epoch_ns" SESSION_DEADLINE_EPOCH_NS="$session_deadline_epoch_ns" SESSION_START_LOCAL="$session_start_local" SESSION_ELAPSED_SECONDS="$session_elapsed_seconds" SMOKE_STATUS="$smoke_status" SMOKE_CHILD_PID="$smoke_child_pid" SMOKE_CHILD_GONE="$smoke_child_gone" SMOKE_CHILD_CLEANUP_REQUIRED="$smoke_child_cleanup_required" PYTHON_TIMEOUT_SECONDS="$python_timeout_seconds" TIMEOUT_PID="$timeout_pid" PYTHON_PID="$python_pid" PYTHON_EXIT_STATUS="$python_exit_status" PYTHON_PROCESS_GONE="$python_process_gone" PYTHON_CLEANUP_REQUIRED="$python_cleanup_required" RUN_STATE_UPDATE_STATUS="$run_state_update_status" ROOT="$ROOT" IDENTITY="$identity" ARCHIVE="$archive" ROW_MANIFEST="$row_manifest" PHASE3A_RECEIPT="$phase3a_receipt" PHASE3A_REVIEW="$phase3a_review" "$PYTHON" - <<'PY'
import hashlib, json, os, time
from pathlib import Path
root = Path(os.environ["ROOT"])
source_files = ["scripts/launch_reviewer_phase3_attempt6_tmux.sh", "scripts/run_reviewer_phase3_attempt6_in_tmux.sh", "analysis/mark_reviewer_phase3_wrapper_status.py"]
artifacts = {"runtime_identity": Path(os.environ["IDENTITY"]), "row_archive": Path(os.environ["ARCHIVE"]), "row_manifest": Path(os.environ["ROW_MANIFEST"]), "phase3a_receipt": Path(os.environ["PHASE3A_RECEIPT"]), "phase3a_review": Path(os.environ["PHASE3A_REVIEW"])}
payload = {
    "session_start_local": os.environ["SESSION_START_LOCAL"],
    "session_start_epoch": int(os.environ["SESSION_START_EPOCH"]),
    "session_deadline_epoch": int(os.environ["SESSION_DEADLINE_EPOCH"]),
    "session_start_epoch_ns": int(os.environ["SESSION_START_EPOCH_NS"]),
    "session_deadline_epoch_ns": int(os.environ["SESSION_DEADLINE_EPOCH_NS"]),
    "session_elapsed_seconds_at_receipt": int(os.environ["SESSION_ELAPSED_SECONDS"]),
    "timeout_smoke_exit_status": os.environ["SMOKE_STATUS"],
    "timeout_smoke_child_pid": os.environ["SMOKE_CHILD_PID"],
    "timeout_smoke_child_gone": os.environ["SMOKE_CHILD_GONE"] == "true",
    "timeout_smoke_child_cleanup_required": os.environ["SMOKE_CHILD_CLEANUP_REQUIRED"] == "true",
    "python_timeout_seconds": int(os.environ["PYTHON_TIMEOUT_SECONDS"]),
    "timeout_process_pid": os.environ["TIMEOUT_PID"],
    "analysis_python_pid": os.environ["PYTHON_PID"],
    "analysis_python_exit_status": os.environ["PYTHON_EXIT_STATUS"],
    "analysis_python_process_gone": os.environ["PYTHON_PROCESS_GONE"] == "true",
    "analysis_python_cleanup_required": os.environ["PYTHON_CLEANUP_REQUIRED"] == "true",
    "run_state_update_status": os.environ["RUN_STATE_UPDATE_STATUS"],
    "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_files},
    "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in artifacts.items()},
    "receipt_written_epoch_ns": time.time_ns(),
}
path = Path(os.environ["RECEIPT_PATH"])
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}

if [[ -e "$receipt" || -e "$log_file" || -e "$out_dir" || -e "$temp_cache" || -e "$smoke_pid_file" || -e "$smoke_log_file" ]]; then
    printf 'Refusing to overwrite an attempt-6 diagnostic artifact.\n' >&2
    exit 2
fi
if [[ ! -f "$identity" || ! -f "$archive" || ! -f "$row_manifest" || ! -f "$phase3a_review" ]]; then
    printf 'Runtime identity, row archive, and independent Phase 3A PASS clearance are required before Phase 3B.\n' >&2
    exit 3
fi
"$PYTHON" analysis/verify_reviewer_phase3a_clearance.py --identity "$identity" --archive "$archive" --manifest "$row_manifest" --receipt "$phase3a_receipt" --review "$phase3a_review" >/dev/null

set +e
timeout --signal=TERM --kill-after=2s 2s env PID_FILE="$smoke_pid_file" "$PYTHON" -c 'import os,time; open(os.environ["PID_FILE"],"w").write(str(os.getpid())); time.sleep(30)' >"$smoke_log_file" 2>&1
smoke_status=$?
set -e
[[ -s "$smoke_pid_file" ]] && smoke_child_pid=$(<"$smoke_pid_file")
if [[ "$smoke_status" == "124" && -n "$smoke_child_pid" && ! -e "/proc/$smoke_child_pid" ]]; then
    smoke_child_gone=true
else
    if [[ -n "$smoke_child_pid" && -e "/proc/$smoke_child_pid" ]]; then
        smoke_child_cleanup_required=true
        kill -TERM "$smoke_child_pid" 2>/dev/null || true
        sleep 0.2
        kill -KILL "$smoke_child_pid" 2>/dev/null || true
    fi
    session_elapsed_seconds=$(( $(date +%s) - session_start_epoch ))
    write_receipt
    exit 4
fi

now_epoch=$(date +%s)
now_epoch_ns=$(date +%s%N)
remaining_ns=$((session_deadline_epoch_ns - now_epoch_ns))
remaining_seconds=$((remaining_ns / 1000000000))
python_timeout_seconds=$((remaining_seconds - TERMINATION_AND_RECEIPT_RESERVE_SECONDS))
external_timeout_ceiling=$((PYTHON_BUDGET_SECONDS + 5))
if (( python_timeout_seconds > external_timeout_ceiling )); then python_timeout_seconds=$external_timeout_ceiling; fi
if (( python_timeout_seconds <= 0 )); then
    session_elapsed_seconds=$((now_epoch - session_start_epoch))
    write_receipt
    exit 5
fi
timeout --signal=TERM --kill-after=5s "$python_timeout_seconds"s "$PYTHON" analysis/run_reviewer_phase3_decoder_diagnostics.py --gpu 1 --out-dir "$out_dir" --temp-cache "$temp_cache" --runtime-identity "$identity" --row-archive "$archive" --row-manifest "$row_manifest" --phase3a-receipt "$phase3a_receipt" --phase3a-review "$phase3a_review" >"$log_file" 2>&1 &
timeout_pid=$!
for _ in $(seq 1 50); do
    python_pid=$(pgrep -P "$timeout_pid" || true)
    [[ -n "$python_pid" ]] && break
    sleep 0.1
done
set +e
wait "$timeout_pid"
python_exit_status=$?
set -e
if [[ -n "$python_pid" && -e "/proc/$python_pid" ]]; then
    python_cleanup_required=true
    kill -TERM "$python_pid" 2>/dev/null || true
    sleep 1
    kill -KILL "$python_pid" 2>/dev/null || true
fi
if [[ -n "$python_pid" && ! -e "/proc/$python_pid" ]]; then python_process_gone=true; fi
session_elapsed_seconds=$(( $(date +%s) - session_start_epoch ))
if [[ -d "$out_dir" ]]; then
    set +e
    "$PYTHON" analysis/mark_reviewer_phase3_wrapper_status.py --out-dir "$out_dir" --exit-status "$python_exit_status"
    state_update_status=$?
    set -e
    if [[ "$state_update_status" == "0" ]]; then
        run_state_update_status=checked
    else
        run_state_update_status=failed
    fi
fi
write_receipt
receipt_mtime_ns=$("$PYTHON" -c 'import os,sys; print(os.stat(sys.argv[1]).st_mtime_ns)' "$receipt")
if [[ "$python_process_gone" != "true" || "$python_cleanup_required" == "true" || "$receipt_mtime_ns" -gt "$session_deadline_epoch_ns" || "$run_state_update_status" == "failed" ]]; then
    printf 'Analysis process or receipt exceeded the reviewed execution gate.\n' >&2
    exit 6
fi
exit "$python_exit_status"
