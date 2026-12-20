#!/usr/bin/env python3
"""Evaluate one SG-SRAN inference summary with the paper-facing metric set."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OLD_EVAL_DIR = ROOT / "Paper" / "EBSD_SR_Nature_old" / "evals"
for path in (ROOT, OLD_EVAL_DIR, ROOT / "analysis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_new_learned_baselines as enb  # noqa: E402
import export_test_psnr_ssim_ipf as ipf_eval  # noqa: E402
from evaluate_boundary_spurious_composition import count_spurious_for_sample  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_summary(path: Path, task: str) -> dict:
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["task"] = task
    summary["summary_path"] = str(path)
    return summary


def _sym_ops(symmetry: str, device: torch.device) -> torch.Tensor:
    ops = torch.as_tensor(
        proper_symmetry_quaternions(resolve_symmetry(symmetry)),
        dtype=torch.float64,
        device=device,
    ).clone()
    ops[:, 1:] *= -1.0
    return ops


def _orientation_metrics(summary: dict, method: str, symmetry: str, device: torch.device) -> tuple[dict, list[dict]]:
    row, sample_rows = enb._evaluate_orientation_gpu(
        summary,
        method,
        device=device,
        symmetry=symmetry,
        sr_provider=None,
    )
    all_mis = []
    ops = _sym_ops(symmetry, device)
    for record in summary["records"]:
        sr = torch.from_numpy(enb._load_record_array(record, "sr_npy")).to(
            device=device, dtype=torch.float64
        )
        hr = torch.from_numpy(enb._load_record_array(record, "hr_npy")).to(
            device=device, dtype=torch.float64
        )
        all_mis.append(enb._misorientation_torch(sr, hr, ops).detach().cpu().numpy().reshape(-1))
    mis = np.concatenate(all_mis).astype(np.float64)
    row["p68_deg"] = float(np.percentile(mis, 68))
    row["p90_deg"] = float(np.percentile(mis, 90))
    row["p95_deg"] = float(np.percentile(mis, 95))
    row["p99_deg"] = float(np.percentile(mis, 99))
    row["num_samples"] = int(summary.get("num_samples", len(summary.get("records", []))))
    row["summary"] = str(summary.get("summary_path", ""))
    return row, sample_rows


def _ipf_metrics(summary: dict, method: str, symmetry: str) -> dict:
    ipf_eval.SYM = resolve_symmetry(symmetry)
    row, _ = ipf_eval.evaluate_method(summary, method, ipf_eval.provider_from_saved_sr)
    return {
        "psnr_ipf_xyz_db": float(row["psnr_mean_xyz"]),
        "ssim_ipf_xyz": float(row["ssim_mean_xyz"]),
    }


def _composition_metrics(summary: dict, symmetry: str, device: str, threshold_deg: float, chunk_centers: int) -> dict:
    ops_np = proper_symmetry_quaternions(resolve_symmetry(symmetry)).astype(np.float32)
    ops_np[:, 1:] *= -1.0
    totals = {
        "gt_boundary_centers": 0,
        "boundary_window_observations": 0,
        "spurious_observations": 0,
        "gt_orientation_groups": 0,
        "recovered_gt_orientation_groups": 0,
    }
    for record in summary["records"]:
        hr = enb._load_record_array(record, "hr_npy")
        sr = enb._load_record_array(record, "sr_npy")
        stats = count_spurious_for_sample(
            hr,
            sr,
            ops_np,
            device=device,
            threshold_deg=threshold_deg,
            chunk_centers=chunk_centers,
        )
        for key in totals:
            totals[key] += int(stats[key])
    denom = totals["boundary_window_observations"]
    spurious = float(totals["spurious_observations"] / denom) if denom else float("nan")
    precision = float(1.0 - spurious) if denom else float("nan")
    group_denom = totals["gt_orientation_groups"]
    recall = (
        float(totals["recovered_gt_orientation_groups"] / group_denom)
        if group_denom
        else float("nan")
    )
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if np.isfinite(precision) and np.isfinite(recall) and precision + recall
        else float("nan")
    )
    return {
        **totals,
        "spurious_rate": spurious,
        "composition_precision": precision,
        "composition_recall": recall,
        "composition_f1": f1,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--label", default="SG-SRAN")
    parser.add_argument("--task", default="IN718 4x4")
    parser.add_argument("--symmetry", default="O", choices=("O", "Oh", "D6", "D6h"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--composition-device", default=None)
    parser.add_argument("--skip-composition", action="store_true")
    parser.add_argument("--threshold-deg", type=float, default=5.0)
    parser.add_argument("--chunk-centers", type=int, default=8192)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    summary_path = _resolve(args.summary)
    summary = _load_summary(summary_path, args.task)
    device = torch.device(args.device)
    composition_device = args.composition_device or args.device

    row, sample_rows = _orientation_metrics(summary, args.label, args.symmetry, device)
    row.update(_ipf_metrics(summary, args.label, args.symmetry))
    if not args.skip_composition:
        row.update(
            _composition_metrics(
                summary,
                args.symmetry,
                composition_device,
                args.threshold_deg,
                args.chunk_centers,
            )
        )
    row["method"] = args.label
    row["task"] = args.task
    row["symmetry"] = args.symmetry

    payload = {
        "summary": row,
        "per_sample_orientation": sample_rows,
        "protocol": {
            "misorientation": "symmetry-aware per-pixel degrees",
            "boundary_f1": "4-neighbour 5 degree boundary mask, pooled",
            "composition_f1": "8-neighbour HR boundary centres, 3x3 windows, 5 degree tolerance",
            "ipf": "mean PSNR/SSIM over IPF-X/Y/Z RGB renderings",
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(args.out_csv, [row])

    print(json.dumps(row, indent=2), flush=True)
    print(f"Wrote {args.out_json}", flush=True)
    print(f"Wrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
