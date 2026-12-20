#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
SESSION_BUDGET_SECONDS=120
RESERVE_SECONDS=15
session_start_epoch_ns=$REVIEWER_SESSION_START_EPOCH_NS
session_deadline_epoch_ns=$((session_start_epoch_ns + SESSION_BUDGET_SECONDS * 1000000000))
session_start_epoch=$((session_start_epoch_ns / 1000000000))
session_deadline_epoch=$((session_deadline_epoch_ns / 1000000000))
session_start_local=$(date -d "@$session_start_epoch" --iso-8601=seconds)
cd "$ROOT"
identity="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json"
archive="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz"
manifest="$ROOT/analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json"
receipt="$ROOT/analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json"
log_file="/tmp/reviewer_phase3_dictionary_preflight_20261216_attempt5.log"
smoke_pid_file="/tmp/reviewer_phase3_preflight_smoke_$BASHPID.pid"
smoke_log_file="/tmp/reviewer_phase3_preflight_smoke_$BASHPID.log"
if [[ -e "$identity" || -e "$archive" || -e "$manifest" || -e "$receipt" || -e "$log_file" ]]; then
    printf 'Refusing to overwrite an attempt-5 preflight artifact.\n' >&2
    exit 2
fi
set +e
timeout --signal=TERM --kill-after=2s 1s env PID_FILE="$smoke_pid_file" "$PYTHON" -c 'import os,time; open(os.environ["PID_FILE"],"w").write(str(os.getpid())); time.sleep(30)' >"$smoke_log_file" 2>&1
smoke_status=$?
set -e
smoke_child_pid=""
[[ -s "$smoke_pid_file" ]] && smoke_child_pid=$(<"$smoke_pid_file")
smoke_child_gone=false
smoke_child_cleanup_required=false
if [[ "$smoke_status" == "124" && -n "$smoke_child_pid" && ! -e "/proc/$smoke_child_pid" ]]; then
    smoke_child_gone=true
else
    if [[ -n "$smoke_child_pid" && -e "/proc/$smoke_child_pid" ]]; then
        smoke_child_cleanup_required=true
        kill -TERM "$smoke_child_pid" 2>/dev/null || true
        sleep 0.2
        kill -KILL "$smoke_child_pid" 2>/dev/null || true
    fi
fi
python_timeout_seconds=0
timeout_pid=""
python_pid=""
python_exit_status=not_run
python_process_gone=false
python_cleanup_required=false
if [[ "$smoke_child_gone" == "true" ]]; then
    now_epoch_ns=$(date +%s%N)
    remaining_ns=$((session_deadline_epoch_ns - now_epoch_ns - RESERVE_SECONDS * 1000000000))
    remaining=$((remaining_ns / 1000000000))
    python_timeout_seconds=$((remaining < 100 ? remaining : 100))
fi
if [[ "$smoke_child_gone" == "true" && "$python_timeout_seconds" -gt 0 ]]; then
    timeout --signal=TERM --kill-after=5s "$python_timeout_seconds"s "$PYTHON" analysis/audit_reviewer_phase3_runtime_dictionary_identity.py --gpu 1 --output "$identity" --row-archive "$archive" --row-manifest "$manifest" >"$log_file" 2>&1 &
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
fi
SESSION_START_EPOCH="$session_start_epoch" SESSION_DEADLINE_EPOCH="$session_deadline_epoch" SESSION_START_EPOCH_NS="$session_start_epoch_ns" SESSION_DEADLINE_EPOCH_NS="$session_deadline_epoch_ns" SESSION_START_LOCAL="$session_start_local" SMOKE_STATUS="$smoke_status" SMOKE_CHILD_PID="$smoke_child_pid" SMOKE_CHILD_GONE="$smoke_child_gone" SMOKE_CHILD_CLEANUP_REQUIRED="$smoke_child_cleanup_required" PYTHON_TIMEOUT_SECONDS="$python_timeout_seconds" TIMEOUT_PID="$timeout_pid" PYTHON_PID="$python_pid" PYTHON_EXIT_STATUS="$python_exit_status" PYTHON_PROCESS_GONE="$python_process_gone" PYTHON_CLEANUP_REQUIRED="$python_cleanup_required" IDENTITY_PATH="$identity" ARCHIVE_PATH="$archive" MANIFEST_PATH="$manifest" RECEIPT_PATH="$receipt" ROOT="$ROOT" "$PYTHON" - <<'PY'
import hashlib, json, os, time
from pathlib import Path
from analysis.verify_reviewer_phase3a_clearance import verify_plan_revision
root = Path(os.environ["ROOT"])
plan_identity = verify_plan_revision(root / "Paper/reviewer_revision_plan.md")
files = {"identity": Path(os.environ["IDENTITY_PATH"]), "row_archive": Path(os.environ["ARCHIVE_PATH"]), "row_manifest": Path(os.environ["MANIFEST_PATH"])}
hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None for key, path in files.items()}
payload = {
    "session_start_epoch": int(os.environ["SESSION_START_EPOCH"]),
    "session_deadline_epoch": int(os.environ["SESSION_DEADLINE_EPOCH"]),
    "session_start_epoch_ns": int(os.environ["SESSION_START_EPOCH_NS"]),
    "session_deadline_epoch_ns": int(os.environ["SESSION_DEADLINE_EPOCH_NS"]),
    "session_start_local": os.environ["SESSION_START_LOCAL"],
    "plan_revision": plan_identity["revision"],
    "plan_sha256": plan_identity["sha256"],
    "timeout_smoke_exit_status": int(os.environ["SMOKE_STATUS"]),
    "timeout_smoke_child_pid": os.environ["SMOKE_CHILD_PID"],
    "timeout_smoke_child_gone": os.environ["SMOKE_CHILD_GONE"] == "true",
    "timeout_smoke_child_cleanup_required": os.environ["SMOKE_CHILD_CLEANUP_REQUIRED"] == "true",
    "python_timeout_seconds": int(os.environ["PYTHON_TIMEOUT_SECONDS"]),
    "timeout_process_pid": os.environ["TIMEOUT_PID"],
    "analysis_python_pid": os.environ["PYTHON_PID"],
    "analysis_python_exit_status": os.environ["PYTHON_EXIT_STATUS"],
    "analysis_python_process_gone": os.environ["PYTHON_PROCESS_GONE"] == "true",
    "analysis_python_cleanup_required": os.environ["PYTHON_CLEANUP_REQUIRED"] == "true",
    "artifact_paths": {key: str(path) for key, path in files.items()},
    "artifact_sha256": hashes,
    "analysis_source_sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "analysis/audit_reviewer_phase3_runtime_dictionary_identity.py",
            "analysis/prepare_cubochoric_stratified_dictionaries.py",
            "analysis/verify_reviewer_phase3a_clearance.py",
            "tests/test_reviewer_phase3a_clearance.py",
            "Paper/reviewer_revision_plan.md",
        )
    },
    "wrapper_sha256": hashlib.sha256((root / "scripts/run_reviewer_phase3_dictionary_preflight.sh").read_bytes()).hexdigest(),
    "launcher_sha256": hashlib.sha256((root / "scripts/launch_reviewer_phase3_dictionary_preflight_tmux.sh").read_bytes()).hexdigest(),
    "receipt_written_epoch_ns": time.time_ns(),
}
with Path(os.environ["RECEIPT_PATH"]).open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
receipt_mtime_ns=$("$PYTHON" -c 'import os,sys; print(os.stat(sys.argv[1]).st_mtime_ns)' "$receipt")
if [[ "$smoke_child_gone" != "true" || "$smoke_child_cleanup_required" == "true" || "$python_process_gone" != "true" || "$python_cleanup_required" == "true" || "$python_exit_status" != "0" || "$receipt_mtime_ns" -gt "$session_deadline_epoch_ns" ]]; then
    printf 'Preflight failed a smoke, process, exit-status, or session-deadline gate.\n' >&2
    exit 3
fi
