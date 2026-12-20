#!/usr/bin/env python3
"""Compute p68 misorientation for the paper-facing 4x4 comparison tables."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR_CANDIDATES = (
    ROOT / "Paper" / "Latest_EBSD_SR_Nature_NMI" / "evals",
    ROOT / "Paper" / "EBSD_SR_Nature_v4" / "evals",
    ROOT / "Paper" / "EBSD_SR_Nature_old" / "evals",
)
for path in (ROOT, *(candidate for candidate in EVAL_DIR_CANDIDATES if candidate.exists())):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_anchorless_test_metrics as anchor_eval  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


SEEDS = (42, 43, 44, 45, 46)
OUT_DIR = ROOT / "analysis" / "out" / "p68_table_metrics"

STALE_OCRP_DIR = "iso_embedding_4x4_ocrp_direct_routing_01"
CURRENT_OCRP_DIR = "ocrp_direct_reynolds_isometric_l4_s42"

PARAMS_K = {
    "Nearest": None,
    "Bicubic": None,
    "SLERP": None,
    "Symm-SLERP": None,
    "Atindama inpainting": 25784.0,
    "Q-RBSA-adapted": 6175.0,
    "QEDSR": 1815.0,
    "EDSR": 7241.0,
    "RCAN": 15594.0,
    "SAN": 15862.0,
    "HAN": 16073.0,
    "SG-SRAN": 49.0,
}


def params_k_for(method: str, task: str) -> float | None:
    if method == "SG-SRAN":
        if "Ti64 DIC" in task or "Ti-Al" in task:
            return 27.0
        return 49.0
    return PARAMS_K.get(method)

IN718_BASELINES = OrderedDict(
    [
        ("Atindama inpainting", "atindama"),
        ("Q-RBSA-adapted", "qrbsa"),
        ("QEDSR", "qedsr"),
        ("EDSR", "edsr"),
        ("RCAN", "rcan"),
        ("SAN", "san"),
        ("HAN", "han"),
    ]
)

CONI_BASELINES = OrderedDict(
    [
        ("Atindama inpainting", "atindama_inpainting"),
        ("Q-RBSA-adapted", "qrbsaadapted"),
        ("QEDSR", "qedsr"),
        ("EDSR", "edsr"),
        ("RCAN", "rcan"),
        ("SAN", "san"),
        ("HAN", "han"),
    ]
)

TIAL_BASELINES = OrderedDict(
    [
        ("Atindama inpainting", "atindama_ti64fulltrain_to_tial_4x4"),
        ("Q-RBSA-adapted", "qrbsa_adapted_ti64fulltrain_to_tial_4x4"),
        ("QEDSR", "qedsr_ti64fulltrain_to_tial_4x4"),
        ("EDSR", "edsr_ti64fulltrain_to_tial_4x4"),
        ("RCAN", "rcan_ti64fulltrain_to_tial_4x4"),
        ("SAN", "san_ti64fulltrain_to_tial_4x4"),
        ("HAN", "han_ti64fulltrain_to_tial_4x4"),
    ]
)


def _summary(path: str | Path, task: str) -> dict:
    path = _resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    summary = json.loads(path.read_text())
    summary["task"] = task
    for record in summary.get("records", []):
        for key in ("lr_npy", "hr_npy", "sr_npy", "ipf_png"):
            if isinstance(record.get(key), str):
                record[key] = record[key].replace(STALE_OCRP_DIR, CURRENT_OCRP_DIR)
    summary["summary_path"] = str(path)
    return summary


def _resolve_path(path: str | Path) -> Path:
    path = Path(str(path).replace(STALE_OCRP_DIR, CURRENT_OCRP_DIR))
    return path if path.is_absolute() else ROOT / path


def _load_array(record: dict, key: str) -> np.ndarray:
    return np.load(_resolve_path(record[key])).astype(np.float32)


def _to_hwc4(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"Expected rank-3 quaternion array, got {array.shape}")
    if array.shape[-1] == 4:
        return array
    if array.shape[0] == 4:
        return np.moveaxis(array, 0, -1)
    raise ValueError(f"No quaternion axis found in {array.shape}")


def _fill_and_normalize_quat(array: np.ndarray, eps: float = 1.0e-8) -> tuple[np.ndarray, np.ndarray]:
    q = _to_hwc4(array).astype(np.float64, copy=True)
    finite = np.isfinite(q).all(axis=-1)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    valid = np.logical_and(finite, norm[..., 0] > eps)
    if not np.all(valid):
        if not np.any(valid):
            q[...] = 0.0
            q[..., 0] = 1.0
            norm = np.ones_like(norm)
        else:
            nearest = ndimage.distance_transform_edt(
                ~valid,
                return_distances=False,
                return_indices=True,
            )
            q = q[tuple(nearest)]
            norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, eps)
    q = np.where(q[..., :1] < 0.0, -q, q)
    return q.astype(np.float32, copy=False), valid


def _normalize_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    return torch.where(q[..., :1] < 0.0, -q, q)


def _quat_mul_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(dim=-1)
    w2, x2, y2, z2 = b.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _misorientation_torch(
    prediction: torch.Tensor,
    target: torch.Tensor,
    symmetry_ops: torch.Tensor,
) -> torch.Tensor:
    prediction = _normalize_torch(prediction)
    target = _normalize_torch(target)
    shape = prediction.shape[:-1]
    pred_flat = prediction.reshape(-1, 4)
    target_flat = target.reshape(-1, 4)
    equivalent = _quat_mul_torch(symmetry_ops[:, None, :], target_flat[None, :, :])
    dots = torch.abs((equivalent * pred_flat[None, :, :]).sum(dim=-1))
    best = dots.amax(dim=0).clamp(0.0, 1.0)
    return torch.rad2deg(2.0 * torch.acos(best)).reshape(shape)


def configure_symmetry(group: str, device: torch.device) -> torch.Tensor:
    sym = resolve_symmetry(group)
    sym_quats = proper_symmetry_quaternions(sym)
    anchor_eval.SYM = sym
    anchor_eval.SYM_QUATS = sym_quats
    anchor_eval._SLERP_SYM_OPS_4X4 = anchor_eval.make_symmetry_4x4(
        group, device="cpu", dtype=torch.float32
    )
    ops = torch.as_tensor(sym_quats, dtype=torch.float64, device=device).clone()
    ops[:, 1:] *= -1.0
    return ops


def deterministic_provider(name: str) -> Callable[[dict, np.ndarray, np.ndarray], np.ndarray]:
    if name == "Nearest":
        return lambda _record, lr, hr: anchor_eval.upsample_nn(lr, hr.shape[:2])
    if name == "Bicubic":
        return lambda _record, lr, hr: anchor_eval.upsample_bicubic(lr, hr.shape[:2])
    if name == "SLERP":
        return lambda _record, lr, hr: anchor_eval.upsample_slerp(lr, hr.shape[:2])
    if name == "Symm-SLERP":
        return lambda _record, lr, hr: anchor_eval.upsample_symm_slerp(lr, hr.shape[:2])
    raise KeyError(name)


def evaluate_summary(
    summary: dict,
    method: str,
    device: torch.device,
    symmetry_ops: torch.Tensor,
    sr_provider: Callable[[dict, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict:
    mis_values: list[np.ndarray] = []
    invalid_target_total = 0
    invalid_prediction_total = 0
    sample_count = 0
    for record in summary["records"]:
        lr_raw = _load_array(record, "lr_npy")
        hr_raw = _load_array(record, "hr_npy")
        sr_raw = _load_array(record, "sr_npy") if sr_provider is None else sr_provider(record, lr_raw, hr_raw)

        hr_np, valid_hr = _fill_and_normalize_quat(hr_raw)
        sr_np, valid_sr = _fill_and_normalize_quat(sr_raw)
        valid_metric = np.logical_and(valid_hr, valid_sr)
        invalid_target_total += int(np.count_nonzero(~valid_hr))
        invalid_prediction_total += int(np.count_nonzero(~valid_sr))

        hr = torch.from_numpy(hr_np).to(device=device, dtype=torch.float64)
        sr = torch.from_numpy(sr_np).to(device=device, dtype=torch.float64)
        mis = _misorientation_torch(sr, hr, symmetry_ops).cpu().numpy().astype(np.float32)
        valid_metric = np.logical_and(valid_metric, np.isfinite(mis))
        if not np.any(valid_metric):
            raise RuntimeError(f"No valid pixels for {summary['task']} / {method} / {record.get('sample_id')}")
        mis_values.append(mis[valid_metric].reshape(-1))
        sample_count += 1

    all_mis = np.concatenate(mis_values)
    return {
        "task": summary["task"],
        "method": method,
        "row_type": "single",
        "seed": "",
        "summary": summary["summary_path"],
        "params_k": params_k_for(method, summary["task"]),
        "n_samples": sample_count,
        "valid_pixels": int(all_mis.size),
        "invalid_target_pixels_excluded": invalid_target_total,
        "invalid_prediction_pixels_excluded": invalid_prediction_total,
        "mean_deg": float(np.mean(all_mis)),
        "median_deg": float(np.median(all_mis)),
        "p68_deg": float(np.percentile(all_mis, 68)),
        "p90_deg": float(np.percentile(all_mis, 90)),
        "p95_deg": float(np.percentile(all_mis, 95)),
        "p99_deg": float(np.percentile(all_mis, 99)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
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


def aggregate_seed_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["method"])].append(row)

    out = []
    for (task, method), group in grouped.items():
        group = sorted(group, key=lambda row: int(row["seed"]))
        agg = {
            "task": task,
            "method": method,
            "row_type": "five_seed_mean",
            "seed": ",".join(str(row["seed"]) for row in group),
            "summary": "",
            "params_k": params_k_for(method, task),
            "n_samples": group[0]["n_samples"],
            "valid_pixels": "",
            "invalid_target_pixels_excluded": int(sum(row["invalid_target_pixels_excluded"] for row in group)),
            "invalid_prediction_pixels_excluded": int(sum(row["invalid_prediction_pixels_excluded"] for row in group)),
            "n_seeds": len(group),
        }
        for metric in ("mean_deg", "median_deg", "p68_deg", "p90_deg", "p95_deg", "p99_deg"):
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            agg[metric] = float(np.mean(values))
            agg[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        out.append(agg)
    return out


def rank_rows(rows: list[dict]) -> list[dict]:
    ranked: list[dict] = []
    for task in OrderedDict.fromkeys(row["task"] for row in rows):
        group = [row for row in rows if row["task"] == task]
        for rank, row in enumerate(sorted(group, key=lambda item: float(item["p68_deg"])), start=1):
            out = dict(row)
            out["rank_p68"] = rank
            ranked.append(out)
    return ranked


def markdown_rankings(rows: list[dict]) -> str:
    lines = [
        "# p68 Table Metrics",
        "",
        "Lower p68 symmetry-aware misorientation is better. Learned in-distribution rows are five-seed means.",
        "",
    ]
    for task in OrderedDict.fromkeys(row["task"] for row in rows):
        lines.append(f"## {task}")
        lines.append("")
        lines.append("| Rank | Method | p68 deg | mean deg | median deg | p90 deg |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        group = [row for row in rows if row["task"] == task]
        for row in sorted(group, key=lambda item: int(item["rank_p68"])):
            suffix = ""
            if row.get("row_type") == "five_seed_mean":
                suffix = f" +/- {float(row.get('p68_deg_std', 0.0)):.3f}"
            lines.append(
                f"| {int(row['rank_p68'])} | {row['method']} | "
                f"{float(row['p68_deg']):.3f}{suffix} | "
                f"{float(row['mean_deg']):.3f} | "
                f"{float(row['median_deg']):.3f} | "
                f"{float(row['p90_deg']):.3f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def dataset_specs() -> list[dict]:
    in718_common = (
        ROOT
        / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
        / "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/summary.json"
    )
    ti64_common = (
        ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
        / "ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best/summary.json"
    )
    coni_common = (
        ROOT
        / "experiments/Zero_shot_performance_CoNi_x250/"
        / "ocrp_direct_reynolds_isometric_l4_s42/inference/train_best/summary.json"
    )
    tial_common = (
        ROOT
        / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train/"
        / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json"
    )

    return [
        {
            "task": "IN718 4x4",
            "symmetry": "O",
            "common": in718_common,
            "learned": [
                (
                    method,
                    seed,
                    ROOT
                    / "experiments/IN718/seed_runs"
                    / f"{slug}_4x4_s{seed}/inference/test/summary.json",
                )
                for method, slug in IN718_BASELINES.items()
                for seed in SEEDS
            ]
            + [
                (
                    "SG-SRAN",
                    seed,
                    ROOT
                    / "experiments/IN718/direct_reynolds_isometric_seed_runs"
                    / f"ocrp_direct_reynolds_isometric_l4_s{seed}/inference/test_best/summary.json",
                )
                for seed in SEEDS
            ],
        },
        {
            "task": "Ti64 DIC 4x4",
            "symmetry": "D6",
            "common": ti64_common,
            "learned": [
                (
                    method,
                    seed,
                    ROOT
                    / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs"
                    / f"{slug}_s{seed}/inference/test_best/summary.json",
                )
                for method, slug in [
                    ("EDSR", "edsr"),
                    ("QEDSR", "qedsr"),
                    ("Atindama inpainting", "atindama"),
                    ("Q-RBSA-adapted", "qrbsa"),
                    ("RCAN", "rcan"),
                    ("SAN", "san"),
                    ("HAN", "han"),
                ]
                for seed in SEEDS
            ]
            + [
                (
                    "SG-SRAN",
                    seed,
                    ROOT
                    / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs"
                    / f"ocrp_direct_reynolds_isometric_l6_w5local_s{seed}/inference/test_best/summary.json",
                )
                for seed in SEEDS
            ],
        },
        {
            "task": "IN718 -> CoNi 4x4",
            "symmetry": "O",
            "common": coni_common,
            "learned_single": [
                (
                    method,
                    ROOT
                    / "experiments/Zero_shot_performance_CoNi_x250/learned_baselines_4x4"
                    / f"{slug}/summary.json",
                )
                for method, slug in CONI_BASELINES.items()
            ]
            + [("SG-SRAN", coni_common)],
        },
        {
            "task": "Ti64 DIC -> Ti-Al 4x4",
            "symmetry": "D6",
            "common": tial_common,
            "learned_single": [
                (
                    method,
                    ROOT
                    / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train"
                    / f"{slug}/inference/test_best/summary.json",
                )
                for method, slug in TIAL_BASELINES.items()
            ]
            + [("SG-SRAN", tial_common)],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    device = torch.device(args.device)
    deterministic_methods = ("Nearest", "Bicubic", "SLERP", "Symm-SLERP")
    single_rows: list[dict] = []
    per_seed_rows: list[dict] = []

    for spec in dataset_specs():
        print(f"== {spec['task']} ({spec['symmetry']}) ==", flush=True)
        ops = configure_symmetry(spec["symmetry"], device)
        common = _summary(spec["common"], spec["task"])
        for method in deterministic_methods:
            print(f"deterministic {method}", flush=True)
            row = evaluate_summary(
                common,
                method,
                device,
                ops,
                sr_provider=deterministic_provider(method),
            )
            row["row_type"] = "deterministic"
            single_rows.append(row)

        for method, seed, path in spec.get("learned", []):
            print(f"seed {seed} {method}", flush=True)
            summary = _summary(path, spec["task"])
            row = evaluate_summary(summary, method, device, ops)
            row["row_type"] = "per_seed"
            row["seed"] = seed
            per_seed_rows.append(row)

        for method, path in spec.get("learned_single", []):
            print(f"single {method}", flush=True)
            summary = _summary(path, spec["task"])
            row = evaluate_summary(summary, method, device, ops)
            row["row_type"] = "fixed_checkpoint"
            single_rows.append(row)

    aggregate_rows = aggregate_seed_rows(per_seed_rows)
    final_rows = rank_rows(single_rows + aggregate_rows)
    per_seed_ranked = rank_rows(per_seed_rows)

    payload = {
        "protocol": {
            "metric": "68th percentile of per-pixel symmetry-aware misorientation, degrees",
            "in_distribution_learned_rows": "Each learned p68 is computed per seed over the full held-out split, then reported as five-seed mean/std.",
            "zero_shot_rows": "Rows are fixed source-domain checkpoints evaluated on the target split.",
            "deterministic_rows": "Rows are recomputed from the LR/HR arrays in the SG-SRAN summary for the same split.",
            "tasks": [spec["task"] for spec in dataset_specs()],
            "symmetry_groups": {spec["task"]: spec["symmetry"] for spec in dataset_specs()},
        },
        "ranked_rows": final_rows,
        "per_seed_rows": per_seed_ranked,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "p68_table_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(args.out_dir / "p68_table_metrics.csv", final_rows)
    write_csv(args.out_dir / "p68_per_seed_metrics.csv", per_seed_ranked)
    (args.out_dir / "p68_rankings.md").write_text(markdown_rankings(final_rows))

    print(f"Wrote {args.out_dir / 'p68_table_metrics.csv'}", flush=True)
    print(f"Wrote {args.out_dir / 'p68_rankings.md'}", flush=True)


if __name__ == "__main__":
    main()
