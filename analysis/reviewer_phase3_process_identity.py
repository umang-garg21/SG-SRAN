"""Write and verify Linux process markers without trusting a reused PID."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def process_start_ticks(pid: int) -> int:
    stat_path = Path(f"/proc/{int(pid)}/stat")
    stat = stat_path.read_text(encoding="utf-8")
    closing_paren = stat.rfind(")")
    if closing_paren < 0:
        raise ValueError(f"Malformed process stat for PID {pid}")
    fields_from_state = stat[closing_paren + 2 :].split()
    if len(fields_from_state) <= 19:
        raise ValueError(f"Process stat for PID {pid} lacks the start-time field")
    return int(fields_from_state[19])


def write_process_marker(path: Path, pid: int | None = None) -> dict[str, int]:
    pid = os.getpid() if pid is None else int(pid)
    marker = {
        "pid": pid,
        "process_start_ticks": process_start_ticks(pid),
        "started_epoch_ns": time.time_ns(),
    }
    path = path.resolve()
    with path.open("x", encoding="utf-8") as handle:
        json.dump(marker, handle, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return marker


def read_process_marker(path: Path) -> dict[str, int]:
    marker = json.loads(path.read_text(encoding="utf-8"))
    pid = int(marker["pid"])
    start_ticks = int(marker["process_start_ticks"])
    if pid <= 0 or start_ticks < 0:
        raise ValueError("Process marker contains invalid identity fields")
    return {"pid": pid, "process_start_ticks": start_ticks, "started_epoch_ns": int(marker["started_epoch_ns"])}


def marker_process_is_alive(path: Path) -> bool:
    marker = read_process_marker(path)
    try:
        current_ticks = process_start_ticks(marker["pid"])
    except FileNotFoundError:
        return False
    return current_ticks == marker["process_start_ticks"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--pid", action="store_true")
    parser.add_argument("--alive", action="store_true")
    args = parser.parse_args()
    modes = sum((args.write, args.pid, args.alive))
    if modes != 1:
        parser.error("choose exactly one of --write, --pid, or --alive")
    if args.write:
        print(json.dumps(write_process_marker(args.path), sort_keys=True))
    elif args.pid:
        print(read_process_marker(args.path)["pid"])
    else:
        print("true" if marker_process_is_alive(args.path) else "false")


if __name__ == "__main__":
    main()
