"""Persist one non-resettable wall-clock budget for a reviewer experiment attempt."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _read_valid_state(path: Path, attempt: int, budget_seconds: int) -> dict[str, int]:
    state = json.loads(path.read_text(encoding="utf-8"))
    start_ns = int(state["start_epoch_ns"])
    if state.get("attempt") != attempt or state.get("budget_seconds") != budget_seconds:
        raise ValueError("Existing budget state belongs to a different attempt or budget")
    if int(state.get("deadline_epoch_ns", -1)) != start_ns + budget_seconds * 1_000_000_000:
        raise ValueError("Existing budget state has an inconsistent deadline")
    return {"start_epoch_ns": start_ns, "deadline_epoch_ns": start_ns + budget_seconds * 1_000_000_000}


def persist_or_reuse_budget_start(
    path: Path, *, attempt: int, budget_seconds: int, proposed_start_ns: int
) -> dict[str, int]:
    """Create the attempt clock once; a retry always receives its original deadline."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return _read_valid_state(path, attempt, budget_seconds)

    state = {
        "attempt": attempt,
        "budget_seconds": budget_seconds,
        "start_epoch_ns": proposed_start_ns,
        "deadline_epoch_ns": proposed_start_ns + budget_seconds * 1_000_000_000,
        "created_epoch_ns": time.time_ns(),
    }
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        return _read_valid_state(path, attempt, budget_seconds)

    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return _read_valid_state(path, attempt, budget_seconds)


def ensure_event_log(path: Path) -> None:
    """Create an empty append-only event log without replacing prior records."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        return
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def record_attempt_refusal(
    state_path: Path,
    event_path: Path,
    *,
    stage: str,
    exit_status: int,
    analysis_started: bool = False,
    event_time_ns: int | None = None,
) -> dict[str, object]:
    """Append durable refusal evidence tied to the single persisted budget."""
    if not stage.strip():
        raise ValueError("refusal stage must be non-empty")
    if analysis_started:
        raise ValueError("refusal records are only for exits before analysis starts")
    state_path = state_path.resolve()
    event_path = event_path.resolve()
    state = _read_valid_state(state_path, attempt=12, budget_seconds=1440)
    event_ns = time.time_ns() if event_time_ns is None else int(event_time_ns)
    start_ns = state["start_epoch_ns"]
    record: dict[str, object] = {
        "attempt": 12,
        "event_type": "pre_analysis_refusal",
        "stage": stage,
        "exit_status": int(exit_status),
        "analysis_started": False,
        "start_epoch_ns": start_ns,
        "deadline_epoch_ns": state["deadline_epoch_ns"],
        "event_epoch_ns": event_ns,
        "elapsed_ns": max(0, event_ns - start_ns),
    }
    ensure_event_log(event_path)
    descriptor = os.open(event_path, os.O_WRONLY | os.O_APPEND)
    try:
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        raise
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--attempt", type=int, default=12)
    parser.add_argument("--budget-seconds", type=int, default=1440)
    parser.add_argument("--proposed-start-ns", type=int)
    parser.add_argument("--ensure-events", action="store_true")
    parser.add_argument("--record-refusal", action="store_true")
    parser.add_argument("--stage")
    parser.add_argument("--exit-status", type=int)
    args = parser.parse_args()
    if args.ensure_events:
        if args.events is None:
            parser.error("--events is required with --ensure-events")
        ensure_event_log(args.events)
    elif args.record_refusal:
        if args.events is None or args.stage is None or args.exit_status is None:
            parser.error("--events, --stage, and --exit-status are required with --record-refusal")
        record_attempt_refusal(
            args.state,
            args.events,
            stage=args.stage,
            exit_status=args.exit_status,
        )
    else:
        if args.proposed_start_ns is None:
            parser.error("--proposed-start-ns is required when creating or reusing the budget")
        state = persist_or_reuse_budget_start(
            args.state,
            attempt=args.attempt,
            budget_seconds=args.budget_seconds,
            proposed_start_ns=args.proposed_start_ns,
        )
        print(state["start_epoch_ns"])


if __name__ == "__main__":
    main()
