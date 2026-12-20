#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
SESSION_BUDGET_SECONDS=$((49 * 60))
PYTHON_BUDGET_SECONDS=$((49 * 60))
TERMINATION_AND_RECEIPT_RESERVE_SECONDS=30

session_start_epoch=${REVIEWER_SESSION_START_EPOCH:?launcher must timestamp before tmux startup}
session_start_local=$(date -d "@$session_start_epoch" --iso-8601=seconds)
session_deadline_epoch=$((session_start_epoch + SESSION_BUDGET_SECONDS))
cd "$ROOT"

out_dir="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261215_attempt4"
temp_cache="/tmp/reviewer_phase3_decoder_cache_20261215_attempt4"
receipt="$ROOT/analysis/out/reviewer_phase3/decoder_diagnostics_20261215_attempt4_wrapper_receipt.json"
log_file="/tmp/reviewer_phase3_decoder_diagnostics_20261215_attempt4.log"
smoke_pid_file="/tmp/reviewer_phase3_timeout_smoke_${BASHPID}.pid"
smoke_log_file="/tmp/reviewer_phase3_timeout_smoke_${BASHPID}.log"

write_receipt() {
    RECEIPT_PATH="$receipt" \
    SESSION_START_EPOCH="$session_start_epoch" \
    SESSION_DEADLINE_EPOCH="$session_deadline_epoch" \
    SESSION_START_LOCAL="$session_start_local" \
    SESSION_ELAPSED_SECONDS="${SESSION_ELAPSED_SECONDS:-0}" \
    SMOKE_STATUS="${smoke_status:-not_run}" \
    SMOKE_CHILD_PID="${smoke_child_pid:-}" \
    SMOKE_CHILD_GONE="${smoke_child_gone:-false}" \
    SMOKE_CHILD_CLEANUP_REQUIRED="${smoke_child_cleanup_required:-false}" \
    PYTHON_TIMEOUT_SECONDS="${python_timeout_seconds:-0}" \
    TIMEOUT_PID="${timeout_pid:-}" \
    PYTHON_PID="${python_pid:-}" \
    PYTHON_EXIT_STATUS="${python_exit_status:-not_run}" \
    PYTHON_PROCESS_GONE="${python_process_gone:-false}" \
    PYTHON_CLEANUP_REQUIRED="${python_cleanup_required:-false}" \
    "$PYTHON" - <<'PY'
import json
import hashlib
import os
import time
from pathlib import Path

path = Path(os.environ["RECEIPT_PATH"])
path.parent.mkdir(parents=True, exist_ok=True)
root = Path("/data/home/umang/Materials/Reynolds-QSR_paper")
source_hashes = {}
for relative_path in (
    "scripts/launch_reviewer_phase3_tmux.sh",
    "scripts/run_reviewer_phase3_in_tmux.sh",
):
    source_hashes[relative_path] = hashlib.sha256((root / relative_path).read_bytes()).hexdigest()
payload = {
    "session_start_local": os.environ["SESSION_START_LOCAL"],
    "session_start_epoch": int(os.environ["SESSION_START_EPOCH"]),
    "session_deadline_epoch": int(os.environ["SESSION_DEADLINE_EPOCH"]),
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
    "launcher_and_wrapper_sha256": source_hashes,
    "receipt_written_epoch": int(time.time()),
}
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
}

if [[ -e "$receipt" || -e "$log_file" || -e "$out_dir" || -e "$temp_cache" || -e "$smoke_pid_file" || -e "$smoke_log_file" ]]; then
    printf 'Refusing to overwrite an existing attempt-3 artifact.\n' >&2
    exit 2
fi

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

set +e
timeout --signal=TERM --kill-after=2s 2s \
    env PID_FILE="$smoke_pid_file" "$PYTHON" \
    -c 'import os,time; open(os.environ["PID_FILE"],"w").write(str(os.getpid())); time.sleep(30)' \
    >"$smoke_log_file" 2>&1
smoke_status=$?
set -e

if [[ -s "$smoke_pid_file" ]]; then
    smoke_child_pid=$(<"$smoke_pid_file")
fi
if [[ "$smoke_status" == "124" && -n "$smoke_child_pid" && ! -e "/proc/$smoke_child_pid" ]]; then
    smoke_child_gone=true
else
    if [[ -n "$smoke_child_pid" && -e "/proc/$smoke_child_pid" ]]; then
        smoke_child_cleanup_required=true
        kill -TERM "$smoke_child_pid" 2>/dev/null || true
        sleep 0.2
        kill -KILL "$smoke_child_pid" 2>/dev/null || true
    fi
    SESSION_ELAPSED_SECONDS=$(( $(date +%s) - session_start_epoch ))
    write_receipt
    printf 'Timeout smoke test failed: status=%s child_pid=%s child_gone=%s\n' \
        "$smoke_status" "$smoke_child_pid" "$smoke_child_gone" >&2
    exit 3
fi

now_epoch=$(date +%s)
remaining_seconds=$((session_deadline_epoch - now_epoch))
python_timeout_seconds=$((remaining_seconds - TERMINATION_AND_RECEIPT_RESERVE_SECONDS))
external_timeout_ceiling=$((PYTHON_BUDGET_SECONDS + 5))
if (( python_timeout_seconds > external_timeout_ceiling )); then
    python_timeout_seconds=$external_timeout_ceiling
fi
if (( python_timeout_seconds <= 0 )); then
    SESSION_ELAPSED_SECONDS=$((now_epoch - session_start_epoch))
    write_receipt
    printf 'No time remains inside the reviewed tmux-session budget.\n' >&2
    exit 4
fi

mkdir -p "$(dirname "$receipt")"
timeout --signal=TERM --kill-after=5s "${python_timeout_seconds}s" \
    "$PYTHON" analysis/run_reviewer_phase3_decoder_diagnostics.py \
    --gpu 1 --out-dir "$out_dir" --temp-cache "$temp_cache" \
    >"$log_file" 2>&1 &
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
if [[ -n "$python_pid" && ! -e "/proc/$python_pid" ]]; then
    python_process_gone=true
fi
SESSION_ELAPSED_SECONDS=$(( $(date +%s) - session_start_epoch ))
write_receipt

if [[ "$python_process_gone" != "true" ]]; then
    printf 'Analysis Python process is still present after timeout completion.\n' >&2
    exit 5
fi
if [[ "$python_cleanup_required" == "true" ]]; then
    printf 'The external timeout did not terminate Python; cleanup was required.\n' >&2
    exit 6
fi
exit "$python_exit_status"
