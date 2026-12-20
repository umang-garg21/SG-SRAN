#!/usr/bin/env python3
"""Evaluate Ti64_DIC OCRP w5-local five-seed main-HCP sweep."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np
import torch
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "Paper/EBSD_SR_Nature_v4/evals"
for path in (ROOT, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_new_learned_baselines as enb  # noqa: E402
import export_test_psnr_ssim_ipf as ipf_eval  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


RUN_ROOT = (
    ROOT
    / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs"
)
MANIFEST = RUN_ROOT / "manifest.json"
OUT_DIR = ROOT / "analysis/out/ti64_dic_mclean_full_train_ocrp_w5local_5seed"


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def _symmetry_ops(group: str, device: torch.device) -> torch.Tensor:
    ops = torch.as_tensor(
        proper_symmetry_quaternions(resolve_symmetry(group)),
        dtype=torch.float64,
        device=device,
    ).clone()
    ops[:, 1:] *= -1.0
    return ops


def _load_array(record: dict, key: str) -> np.ndarray:
    return np.load(_resolve_path(record[key])).astype(np.float32)


def _evaluate_summary(summary_path: Path, ops: torch.Tensor) -> dict:
    summary = json.loads(summary_path.read_text())
    all_mis: list[np.ndarray] = []
    interior: list[np.ndarray] = []
    boundary_band: list[np.ndarray] = []
    tp_total = fp_total = fn_total = 0
    nonfinite = 0

    for record in summary["records"]:
        sr_np = _load_array(record, "sr_npy")
        hr_np = _load_array(record, "hr_npy")
        sr = torch.from_numpy(sr_np).to(device=ops.device, dtype=torch.float64)
        hr = torch.from_numpy(hr_np).to(device=ops.device, dtype=torch.float64)
        mis = enb._misorientation_torch(sr, hr, ops).cpu().numpy().astype(np.float32)
        pred_boundary = enb._boundary_mask_torch(sr, ops).cpu().numpy()
        ref_boundary = enb._boundary_mask_torch(hr, ops).cpu().numpy()
        ref_band = binary_dilation(ref_boundary, iterations=5)

        tp_total += int(np.logical_and(pred_boundary, ref_boundary).sum())
        fp_total += int(np.logical_and(pred_boundary, np.logical_not(ref_boundary)).sum())
        fn_total += int(np.logical_and(np.logical_not(pred_boundary), ref_boundary).sum())

        finite = np.isfinite(mis)
        nonfinite += int((~finite).sum())
        all_mis.append(mis[finite])
        interior.append(mis[np.logical_and(~ref_band, finite)])
        boundary_band.append(mis[np.logical_and(ref_band, finite)])

    mis_all = np.concatenate(all_mis)
    mis_interior = np.concatenate(interior)
    mis_boundary = np.concatenate(boundary_band)
    denom = 2 * tp_total + fp_total + fn_total
    boundary_f1 = (2.0 * tp_total / denom) if denom else float("nan")
    precision = tp_total / (tp_total + fp_total) if tp_total + fp_total else float("nan")
    recall = tp_total / (tp_total + fn_total) if tp_total + fn_total else float("nan")

    return {
        "n_samples": int(summary["num_samples"]),
        "valid_pixels": int(mis_all.size),
        "mean_deg": float(np.mean(mis_all)),
        "median_deg": float(np.median(mis_all)),
        "p90_deg": float(np.percentile(mis_all, 90)),
        "p95_deg": float(np.percentile(mis_all, 95)),
        "p99_deg": float(np.percentile(mis_all, 99)),
        "boundary_precision": float(precision),
        "boundary_recall": float(recall),
        "boundary_f1": float(boundary_f1),
        "interior_mean_deg": float(np.mean(mis_interior)),
        "boundary_band_mean_deg": float(np.mean(mis_boundary)),
        "frac_gt1_deg": float(np.mean(mis_all > 1.0)),
        "frac_gt2_deg": float(np.mean(mis_all > 2.0)),
        "frac_gt5_deg": float(np.mean(mis_all > 5.0)),
        "frac_gt10_deg": float(np.mean(mis_all > 10.0)),
        "nonfinite_pixels": int(nonfinite),
    }


def _evaluate_ipf(summary_path: Path, symmetry_name: str) -> dict:
    summary = json.loads(summary_path.read_text())
    summary["task"] = "Ti64_DIC main HCP 4x4"
    ipf_eval.SYM = resolve_symmetry(symmetry_name)
    row, _ = ipf_eval.evaluate_method(
        summary,
        "OCRP w5-local",
        ipf_eval.provider_from_saved_sr,
    )
    return {
        "psnr_ipf_xyz_db": float(row["psnr_mean_xyz"]),
        "ssim_ipf_xyz": float(row["ssim_mean_xyz"]),
    }


def _aggregate(rows: list[dict]) -> list[dict]:
    metrics = [
        "mean_deg",
        "median_deg",
        "p90_deg",
        "p95_deg",
        "p99_deg",
        "boundary_precision",
        "boundary_recall",
        "boundary_f1",
        "interior_mean_deg",
        "boundary_band_mean_deg",
        "frac_gt1_deg",
        "frac_gt2_deg",
        "frac_gt5_deg",
        "frac_gt10_deg",
        "psnr_ipf_xyz_db",
        "ssim_ipf_xyz",
    ]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    out = []
    for method, group in grouped.items():
        agg = {
            "row_type": "aggregate",
            "dataset": "Ti64_DIC_Mclean",
            "method": method,
            "n_seeds": len(group),
            "n_samples_per_seed": group[0]["n_samples"] if group else None,
        }
        for metric in metrics:
            values = np.asarray([row[metric] for row in group], dtype=np.float64)
            agg[f"{metric}_mean"] = float(np.mean(values))
            agg[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        out.append(agg)
    return out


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
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    symmetry_name = manifest.get("material_symmetry", "D6h")
    ops = _symmetry_ops(symmetry_name, device)

    per_seed = []
    missing = []
    for run in manifest["runs"]:
        summary_path = Path(run["summary"])
        if not summary_path.exists():
            missing.append(str(summary_path))
            continue
        row = {
            "row_type": "per_seed",
            "dataset": "Ti64_DIC_Mclean",
            "method": "OCRP w5-local",
            "seed": int(run["seed"]),
            "summary": str(summary_path),
        }
        row.update(_evaluate_summary(summary_path, ops))
        row.update(_evaluate_ipf(summary_path, symmetry_name))
        per_seed.append(row)
        print(
            f"seed {row['seed']}: mean={row['mean_deg']:.4f} "
            f"p95={row['p95_deg']:.4f} p99={row['p99_deg']:.4f} "
            f"BF1={row['boundary_f1']:.4f} "
            f"PSNR={row['psnr_ipf_xyz_db']:.3f} SSIM={row['ssim_ipf_xyz']:.4f}",
            flush=True,
        )

    if missing and args.strict:
        raise FileNotFoundError("Missing summaries:\n" + "\n".join(missing))
    if not per_seed:
        raise FileNotFoundError("No completed seed summaries found.")

    aggregate = _aggregate(per_seed)
    payload = {"manifest": str(args.manifest), "per_seed": per_seed, "aggregate": aggregate}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "per_seed_metrics.csv", per_seed)
    _write_csv(OUT_DIR / "aggregate_metrics.csv", aggregate)
    _write_csv(OUT_DIR / "metrics.csv", per_seed + aggregate)
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    exp_analysis = RUN_ROOT / "analysis"
    exp_analysis.mkdir(parents=True, exist_ok=True)
    for name in ("per_seed_metrics.csv", "aggregate_metrics.csv", "metrics.csv", "metrics.json"):
        (exp_analysis / name).write_text((OUT_DIR / name).read_text())

    for row in aggregate:
        print(
            f"aggregate {row['method']}: "
            f"mean={row['mean_deg_mean']:.4f}+/-{row['mean_deg_std']:.4f}, "
            f"p95={row['p95_deg_mean']:.4f}+/-{row['p95_deg_std']:.4f}, "
            f"p99={row['p99_deg_mean']:.4f}+/-{row['p99_deg_std']:.4f}, "
            f"BF1={row['boundary_f1_mean']:.4f}+/-{row['boundary_f1_std']:.4f}, "
            f"PSNR={row['psnr_ipf_xyz_db_mean']:.4f}+/-{row['psnr_ipf_xyz_db_std']:.4f}, "
            f"SSIM={row['ssim_ipf_xyz_mean']:.4f}+/-{row['ssim_ipf_xyz_std']:.4f}"
        )
    print(f"Wrote {OUT_DIR / 'metrics.csv'}")


if __name__ == "__main__":
    main()
