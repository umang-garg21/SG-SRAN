#!/usr/bin/env python3
"""Aggregate Ti64_DIC main-HCP 4x4 metrics over five seeds for all methods."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(ROOT / "analysis"))

import metric_panel_hardened as mph  # noqa: E402


EXP_ROOT = ROOT / "experiments" / "Ti64_DIC_Mclean_fresh_4x4_full_Train"
BASELINE_MANIFEST = EXP_ROOT / "baseline_seed_runs" / "manifest.json"
OCRP_MANIFEST = EXP_ROOT / "ocrp_w5local_seed_runs" / "manifest.json"
OUT_DIR = ROOT / "analysis/out/ti64_dic_mclean_full_train_4x4_all_methods_5seed"

CLASSICAL = OrderedDict(
    [
        ("Nearest", None),
        ("Bicubic", None),
        ("SLERP", None),
        ("Symm-SLERP", None),
    ]
)

PARAMS_K = {
    "Nearest": None,
    "Bicubic": None,
    "SLERP": None,
    "Symm-SLERP": None,
    "Atindama": 25784.0,
    "Q-RBSA": 6175.0,
    "QEDSR": 1815.0,
    "EDSR": 7241.0,
    "RCAN": 15594.0,
    "SAN": 15862.0,
    "HAN": 16073.0,
    "SG-SRAN": 27.0,
}

AGG_METRICS = [
    "mean_deg",
    "median_deg",
    "p90_deg",
    "p95_deg",
    "p99_deg",
    "tol1_mean_deg",
    "interior_mean_deg",
    "boundary_band_mean_deg",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
    "boundary_precision_tol1",
    "boundary_recall_tol1",
    "boundary_f1_tol1",
    "grain_count_ratio",
    "grain_log10_size_wasserstein",
    "distance_to_nn_deg",
    "grain_ratio_abs_log10",
    "psnr_ipf_xyz_db",
    "ssim_ipf_xyz",
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def sr_quat_dir(run: dict[str, Any]) -> Path:
    return Path(run["inference_dir"]) / "sr_quaternions"


def summary_path(run: dict[str, Any]) -> Path:
    return Path(run["summary"])


def load_runs(baseline_manifest: Path, ocrp_manifest: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []

    if baseline_manifest.exists():
        base = read_json(baseline_manifest)
        for run in base["runs"]:
            runs.append(
                {
                    "method": run["method"],
                    "seed": int(run["seed"]),
                    "inference_dir": run["inference_dir"],
                    "summary": run["summary"],
                    "source_manifest": str(baseline_manifest),
                }
            )
    else:
        raise FileNotFoundError(baseline_manifest)

    if ocrp_manifest.exists():
        ocrp = read_json(ocrp_manifest)
        for run in ocrp["runs"]:
            runs.append(
                {
                    "method": "SG-SRAN",
                    "seed": int(run["seed"]),
                    "inference_dir": str(Path(run["summary"]).parent),
                    "summary": run["summary"],
                    "source_manifest": str(ocrp_manifest),
                }
            )
    else:
        raise FileNotFoundError(ocrp_manifest)

    return runs


def choose_reference_run(runs: list[dict[str, Any]]) -> dict[str, Any]:
    for run in runs:
        if run["method"] == "SG-SRAN" and summary_path(run).exists():
            return run
    for run in runs:
        if summary_path(run).exists():
            return run
    raise FileNotFoundError("No completed summaries found; cannot build reference records.")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def summarize_run(
    run: dict[str, Any],
    records: list[dict[str, Any]],
    ops: np.ndarray,
    *,
    dataset_name: str,
    dataset_label: str,
    symmetry: str,
) -> dict[str, Any]:
    row = mph.summarize_method(
        dataset_name,
        dataset_label,
        symmetry,
        run["method"],
        sr_quat_dir(run),
        records,
        ops,
    )
    row["row_type"] = "per_seed"
    row["seed"] = int(run["seed"])
    row["summary"] = str(summary_path(run))
    row["params_k"] = PARAMS_K.get(run["method"])
    row["source_manifest"] = run.get("source_manifest", "")
    return row


def summarize_classical(
    records: list[dict[str, Any]],
    ops: np.ndarray,
    *,
    dataset_name: str,
    dataset_label: str,
    symmetry: str,
) -> list[dict[str, Any]]:
    rows = []
    for method, method_dir in CLASSICAL.items():
        row = mph.summarize_method(
            dataset_name,
            dataset_label,
            symmetry,
            method,
            method_dir,
            records,
            ops,
        )
        row["row_type"] = "deterministic"
        row["seed"] = ""
        row["summary"] = ""
        row["params_k"] = PARAMS_K.get(method)
        rows.append(row)
    return rows


def aggregate_rows(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        grouped[row["method"]].append(row)

    out = []
    for method, group in sorted(grouped.items()):
        agg = {
            "row_type": "aggregate",
            "dataset": group[0]["dataset"],
            "dataset_label": group[0]["dataset_label"],
            "symmetry": group[0]["symmetry"],
            "method": method,
            "params_k": PARAMS_K.get(method),
            "n_seeds": len(group),
            "n_samples": group[0]["n_samples"],
            "n_valid_samples": group[0]["n_valid_samples"],
            "invalid_seed_count": int(sum(1 for row in group if int(row["n_invalid_samples"]) > 0)),
            "seeds": ",".join(str(row["seed"]) for row in sorted(group, key=lambda r: int(r["seed"]))),
        }
        for metric in AGG_METRICS:
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            agg[f"{metric}_mean"] = float(np.mean(values))
            agg[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        out.append(agg)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-manifest", type=Path, default=BASELINE_MANIFEST)
    parser.add_argument("--ocrp-manifest", type=Path, default=OCRP_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    runs = load_runs(args.baseline_manifest, args.ocrp_manifest)
    missing = [run for run in runs if not summary_path(run).exists()]
    if missing and args.strict:
        raise FileNotFoundError(
            "Missing summaries:\n" + "\n".join(str(summary_path(run)) for run in missing)
        )
    completed = [run for run in runs if summary_path(run).exists()]
    if not completed:
        raise FileNotFoundError("No completed run summaries found.")

    symmetry = "D6"
    dataset_name = "Ti64_DIC_Mclean_fresh_4x4_full_Train"
    dataset_label = "Ti64 DIC McLean fresh 4x4"
    ops = mph.conjugated_ops(mph.configure_symmetry(symmetry))

    ref_run = choose_reference_run(completed)
    ref_dir = sr_quat_dir(ref_run)
    ids = mph.sample_ids(ref_dir)
    records = mph.preload_dataset_records(ref_dir, ids, ops)

    classical = summarize_classical(
        records,
        ops,
        dataset_name=dataset_name,
        dataset_label=dataset_label,
        symmetry=symmetry,
    )

    per_seed = []
    for run in completed:
        row = summarize_run(
            run,
            records,
            ops,
            dataset_name=dataset_name,
            dataset_label=dataset_label,
            symmetry=symmetry,
        )
        per_seed.append(row)
        print(
            f"{row['method']} seed {row['seed']}: "
            f"mean={row['mean_deg']:.4f} p95={row['p95_deg']:.4f} "
            f"BF1={row['boundary_f1']:.4f} SSIM={row['ssim_ipf_xyz']:.4f}",
            flush=True,
        )

    aggregate = aggregate_rows(per_seed)
    all_rows = classical + per_seed + aggregate
    payload = {
        "baseline_manifest": str(args.baseline_manifest),
        "ocrp_manifest": str(args.ocrp_manifest),
        "reference_run": ref_run,
        "missing": [str(summary_path(run)) for run in missing],
        "classical": classical,
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "classical_metrics.csv", classical)
    write_csv(args.out_dir / "per_seed_metrics.csv", per_seed)
    write_csv(args.out_dir / "aggregate_metrics.csv", aggregate)
    write_csv(args.out_dir / "metrics.csv", all_rows)
    (args.out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    for row in aggregate:
        print(
            f"aggregate {row['method']}: "
            f"mean={row['mean_deg_mean']:.4f}+/-{row['mean_deg_std']:.4f}, "
            f"median={row['median_deg_mean']:.4f}+/-{row['median_deg_std']:.4f}, "
            f"p90={row['p90_deg_mean']:.4f}+/-{row['p90_deg_std']:.4f}, "
            f"p95={row['p95_deg_mean']:.4f}+/-{row['p95_deg_std']:.4f}, "
            f"BF1={row['boundary_f1_mean']:.4f}+/-{row['boundary_f1_std']:.4f}, "
            f"PSNR={row['psnr_ipf_xyz_db_mean']:.3f}+/-{row['psnr_ipf_xyz_db_std']:.3f}, "
            f"SSIM={row['ssim_ipf_xyz_mean']:.4f}+/-{row['ssim_ipf_xyz_std']:.4f}",
            flush=True,
        )
    if missing:
        print(f"Partial evaluation: {len(missing)} missing summaries.")
    print(f"Wrote {args.out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
