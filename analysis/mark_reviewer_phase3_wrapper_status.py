#!/usr/bin/env python3
"""Mark an interrupted Phase 3 run while preserving its partial outputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.verify_reviewer_phase3a_clearance import verify_plan_revision  # noqa: E402


def mark_wrapper_status(out_dir: Path, exit_status: int) -> dict[str, object]:
    out_dir = out_dir.resolve()
    plan_identity = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    state_path = out_dir / "run_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "phase": 3,
            "plan_revision": plan_identity["revision"],
            "plan_sha256": plan_identity["sha256"],
            "partial_streams": sorted(
                str(path.relative_to(out_dir)) for path in out_dir.glob("*.jsonl")
            ),
        }
    if state.get("plan_revision", plan_identity["revision"]) != plan_identity["revision"]:
        raise AssertionError("Interrupted run state has a different reviewer plan revision")
    if state.get("plan_sha256", plan_identity["sha256"]) != plan_identity["sha256"]:
        raise AssertionError("Interrupted run state has a different reviewer plan hash")
    state["plan_revision"] = plan_identity["revision"]
    state["plan_sha256"] = plan_identity["sha256"]

    if state.get("status", "running") == "running":
        state["status"] = "timed_out" if exit_status == 124 else "failed"
        state["stop_reason"] = (
            "The external session timeout stopped the diagnostic process."
            if exit_status == 124
            else f"The diagnostic process exited with status {exit_status} before recording a terminal state."
        )
    state["wrapper_exit_status"] = exit_status
    state["wrapper_observed_epoch_ns"] = time.time_ns()

    temporary_path = state_path.with_name(state_path.name + ".wrapper.tmp")
    with temporary_path.open("x", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, state_path)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exit-status", type=int, required=True)
    args = parser.parse_args()
    state = mark_wrapper_status(args.out_dir, args.exit_status)
    print(json.dumps({"status": state["status"], "exit_status": args.exit_status}))


if __name__ == "__main__":
    main()
