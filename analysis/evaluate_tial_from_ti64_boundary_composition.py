#!/usr/bin/env python3
"""Boundary-window composition audit for Ti64-full-train zero-shot on Ti-Al."""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "analysis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_boundary_spurious_composition as comp  # noqa: E402


OUT_ROOT = ROOT / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train"
OUT_DIR = OUT_ROOT / "analysis"
DEFAULT_PREFIX = "boundary_composition_prf_8nbr_5deg_ti64fulltrain_to_tial"


def parse_gpus(gpus_arg: str) -> list[int]:
    if gpus_arg == "auto":
        if not torch.cuda.is_available():
            return []
        return list(range(torch.cuda.device_count()))
    return [int(item) for item in gpus_arg.split(",") if item.strip()]


def build_jobs() -> list[dict[str, str | None]]:
    ref_dir = OUT_ROOT / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"
    methods: OrderedDict[str, Path | None] = OrderedDict(
        [
            ("Nearest", None),
            ("Bicubic", None),
            ("SLERP", None),
            ("Symm-SLERP", None),
            (
                "Atindama inpainting",
                OUT_ROOT / "atindama_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
            ),
            ("EDSR", OUT_ROOT / "edsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            ("QEDSR", OUT_ROOT / "qedsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            (
                "Q-RBSA-adapted",
                OUT_ROOT / "qrbsa_adapted_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
            ),
            ("RCAN", OUT_ROOT / "rcan_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            ("SAN", OUT_ROOT / "san_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            ("HAN", OUT_ROOT / "han_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            (
                "Phase-kernel PS",
                OUT_ROOT / "phase_kernel_ps_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
            ),
            ("SG-SRAN previous", OUT_ROOT / "ocrp_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"),
            (
                "SG-SRAN",
                OUT_ROOT / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
            ),
        ]
    )
    jobs: list[dict[str, str | None]] = []
    for method, method_dir in methods.items():
        jobs.append(
            {
                "dataset": "Ti64_fulltrain_to_Ti_Al_1pct",
                "dataset_label": "Ti64 full-train to Ti-Al zero-shot",
                "symmetry": "D6",
                "ref_dir": str(ref_dir),
                "method": method,
                "method_dir": None if method_dir is None else str(method_dir),
            }
        )
    return jobs


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold-deg", type=float, default=5.0)
    parser.add_argument("--chunk-centers", type=int, default=8192)
    parser.add_argument("--gpus", default="auto", help="'auto', comma-separated CUDA ids, or 'cpu'")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--out-prefix", default=DEFAULT_PREFIX)
    args = parser.parse_args()

    if args.gpus == "cpu":
        devices = ["cpu"]
    else:
        gpu_ids = parse_gpus(args.gpus)
        if not gpu_ids:
            raise RuntimeError("CUDA is not available; pass --gpus cpu for CPU execution.")
        devices = [f"cuda:{gid}" for gid in gpu_ids]

    jobs = build_jobs()
    workers = min(len(jobs), len(devices) if args.max_workers is None else args.max_workers)
    worker_devices = [devices[i % len(devices)] for i in range(len(jobs))]
    print(f"Running {len(jobs)} jobs with {workers} worker(s) on {devices}", flush=True)

    summaries = []
    per_sample = []
    if workers == 1:
        for job, device in zip(jobs, worker_devices):
            result = comp.run_job(job, device, args.threshold_deg, args.chunk_centers, args.limit_samples)
            summaries.append(result["summary"])
            per_sample.extend(result["per_sample"])
            print(f"done {job['method']}: f1={result['summary']['composition_f1']:.6f}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
            futures = {
                executor.submit(
                    comp.run_job,
                    job,
                    device,
                    args.threshold_deg,
                    args.chunk_centers,
                    args.limit_samples,
                ): job
                for job, device in zip(jobs, worker_devices)
            }
            for future in as_completed(futures):
                job = futures[future]
                result = future.result()
                summaries.append(result["summary"])
                per_sample.extend(result["per_sample"])
                print(f"done {job['method']}: f1={result['summary']['composition_f1']:.6f}", flush=True)

    summaries.sort(key=lambda r: (-r["composition_f1"], r["spurious_rate"], r["method"]))
    per_sample.sort(key=lambda r: (r["method"], r["sample_id"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{args.out_prefix}.csv"
    sample_csv_path = OUT_DIR / f"{args.out_prefix}_per_sample.csv"
    json_path = OUT_DIR / f"{args.out_prefix}.json"
    md_path = OUT_DIR / f"{args.out_prefix}.md"
    comp.write_csv(csv_path, summaries)
    comp.write_csv(sample_csv_path, per_sample)
    comp.write_markdown(md_path, summaries)
    json_path.write_text(
        json.dumps(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "protocol": {
                    "boundary_connectivity": 8,
                    "boundary_threshold_deg": args.threshold_deg,
                    "match_threshold_deg": args.threshold_deg,
                    "window_radius_px": 1,
                    "counting": "overlapping GT boundary windows count separately",
                },
                "rows": summaries,
                "per_sample": per_sample,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {sample_csv_path}", flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
