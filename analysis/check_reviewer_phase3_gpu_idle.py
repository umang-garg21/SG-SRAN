#!/usr/bin/env python3
"""Fail closed unless the requested GPU is the expected, idle device."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess


def parse_gpu_status(
    gpu_row: str,
    process_rows: str,
    *,
    expected_uuid: str,
    max_memory_mib: int = 512,
) -> dict[str, object]:
    fields = next(csv.reader([gpu_row], skipinitialspace=True))
    if len(fields) != 3:
        raise RuntimeError(f"Unexpected nvidia-smi GPU query: {gpu_row!r}")
    uuid, utilization, memory = (field.strip() for field in fields)
    if uuid != expected_uuid:
        raise RuntimeError(f"GPU UUID mismatch: expected {expected_uuid}, found {uuid}")
    try:
        utilization_pct = int(re.sub(r"\s*%$", "", utilization))
        memory_mib = int(re.sub(r"\s*(?:MiB)?$", "", memory))
    except ValueError as exc:
        raise RuntimeError(f"Invalid nvidia-smi utilization/memory values: {gpu_row!r}") from exc
    active_pids = [
        row.strip()
        for row in process_rows.splitlines()
        if row.strip() and "no running processes found" not in row.lower()
    ]
    if utilization_pct != 0 or memory_mib > max_memory_mib or active_pids:
        raise RuntimeError(
            "GPU is not idle: "
            f"utilization={utilization_pct}%, memory={memory_mib} MiB, processes={active_pids}"
        )
    return {
        "gpu_uuid": uuid,
        "utilization_percent": utilization_pct,
        "memory_used_mib": memory_mib,
        "active_compute_pids": [],
    }


def check_gpu_idle(
    gpu: int,
    expected_uuid: str,
    *,
    respect_visible_devices: bool = False,
) -> dict[str, object]:
    selector = str(gpu)
    if respect_visible_devices:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if gpu != 0 or visible != expected_uuid:
            raise RuntimeError(
                "CUDA_VISIBLE_DEVICES must expose only the expected physical GPU "
                f"as logical device 0; got {visible!r}"
            )
        selector = expected_uuid
    query = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-gpu=uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    processes = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    result = parse_gpu_status(
        query.stdout.strip(),
        processes.stdout,
        expected_uuid=expected_uuid,
    )
    result["nvidia_smi_selector"] = selector
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--expected-uuid", required=True)
    parser.add_argument("--respect-visible-devices", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            check_gpu_idle(
                args.gpu,
                args.expected_uuid,
                respect_visible_devices=args.respect_visible_devices,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
