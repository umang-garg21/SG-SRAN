#!/usr/bin/env python3
"""Evaluate two-pass reuse of the paper's 4x4 SG-SRAN checkpoints.

The quantitative experiment starts from HR[::16, ::16], applies the same 4x4
model twice, and compares the second output with HR.  The first output is also
compared with HR[::4, ::4] so error accumulation can be separated by pass.
This is an analysis-only experiment and does not alter paper results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import (  # noqa: E402
    boundary_mask_fast,
    conjugated_ops,
    misorientation_fast,
    tolerant_boundary_f1,
)
from inference.infer_iso_embedding_sr_attn import (  # noqa: E402
    _flatten_quat_chw,
    _load_model_from_checkpoint,
    _resolve_checkpoint,
)
from training.config_utils import load_and_prepare_config  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402


@dataclass(frozen=True)
class MaterialSpec:
    key: str
    label: str
    symmetry: str
    exp_dir: Path
    sample_dir: Path


SPECS = (
    MaterialSpec(
        key="fcc_in718",
        label="IN718 (FCC)",
        symmetry="O",
        exp_dir=ROOT
        / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
        "ocrp_direct_reynolds_isometric_l4_s42",
        sample_dir=ROOT
        / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
        "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/sr_quaternions",
    ),
    MaterialSpec(
        key="hcp_ti6al4v",
        label="Ti-6Al-4V (HCP)",
        symmetry="D6",
        exp_dir=ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
        "ocrp_direct_reynolds_isometric_l6_w5local_s42",
        sample_dir=ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
        "ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best/"
        "sr_quaternions",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "analysis/out/recursive_output_feedback_4x4_seed42",
    )
    parser.add_argument("--force", action="store_true", help="Recompute cached recursive outputs.")
    return parser.parse_args()


def normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def nearest(q: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(q, factor, axis=0), factor, axis=1)


def run_model(model: torch.nn.Module, q_hwc: np.ndarray, device: torch.device) -> np.ndarray:
    q_tensor = torch.from_numpy(normalize_quat(q_hwc)).to(device=device, dtype=torch.float32)
    q_flat, shape = _flatten_quat_chw(q_tensor)
    with torch.no_grad():
        # The fixed dictionary decoder optimizes candidate orientations internally.
        with torch.enable_grad():
            pred = model.forward_sr(q_flat, lr_shape=shape, normalize_input=True)
    out_h, out_w = int(shape[0]) * 4, int(shape[1]) * 4
    if int(pred.shape[0]) != out_h * out_w:
        raise ValueError(f"Unexpected model output {tuple(pred.shape)} for input shape {shape}")
    return normalize_quat(pred.reshape(out_h, out_w, 4).detach().cpu().numpy())


def metric_row(
    *,
    material: str,
    sample_id: int,
    stage: str,
    pred: np.ndarray,
    target: np.ndarray,
    ops: np.ndarray,
) -> tuple[dict[str, object], np.ndarray, tuple[int, int, int]]:
    mis = misorientation_fast(pred, target, ops)
    pred_boundary = boundary_mask_fast(pred, ops, threshold_deg=5.0)
    target_boundary = boundary_mask_fast(target, ops, threshold_deg=5.0)
    tp = int(np.logical_and(pred_boundary, target_boundary).sum())
    fp = int(np.logical_and(pred_boundary, ~target_boundary).sum())
    fn = int(np.logical_and(~pred_boundary, target_boundary).sum())
    denom = 2 * tp + fp + fn
    _p1, _r1, f1_tol1 = tolerant_boundary_f1(pred_boundary, target_boundary, radius=1)
    row: dict[str, object] = {
        "material": material,
        "sample_id": int(sample_id),
        "stage": stage,
        "height": int(target.shape[0]),
        "width": int(target.shape[1]),
        "mean_deg": float(np.mean(mis)),
        "median_deg": float(np.median(mis)),
        "p68_deg": float(np.percentile(mis, 68)),
        "p90_deg": float(np.percentile(mis, 90)),
        "p95_deg": float(np.percentile(mis, 95)),
        "boundary_f1": float(2 * tp / denom) if denom else float("nan"),
        "boundary_f1_tol1": float(f1_tol1),
    }
    return row, mis, (tp, fp, fn)


def pooled_row(
    material: str,
    stage: str,
    rows: list[dict[str, object]],
    errors: list[np.ndarray],
    counts: list[tuple[int, int, int]],
) -> dict[str, object]:
    values = np.concatenate([x.reshape(-1) for x in errors])
    tp = sum(x[0] for x in counts)
    fp = sum(x[1] for x in counts)
    fn = sum(x[2] for x in counts)
    denom = 2 * tp + fp + fn
    return {
        "material": material,
        "sample_id": "pooled",
        "stage": stage,
        "height": "",
        "width": "",
        "mean_deg": float(np.mean(values)),
        "median_deg": float(np.median(values)),
        "p68_deg": float(np.percentile(values, 68)),
        "p90_deg": float(np.percentile(values, 90)),
        "p95_deg": float(np.percentile(values, 95)),
        "boundary_f1": float(2 * tp / denom) if denom else float("nan"),
        "boundary_f1_tol1": float(np.mean([float(x["boundary_f1_tol1"]) for x in rows])),
    }


def render_grid(
    spec: MaterialSpec,
    records: list[dict[str, object]],
    out_path: Path,
) -> None:
    sym = resolve_symmetry(spec.symmetry)
    columns = (
        ("lr16", r"Input ($16\times16$ LR)"),
        ("pass1", r"Pass 1 ($4\times4$ grid)"),
        ("recursive", r"Pass 2 (recursive $16\times16$)"),
        ("nearest16", r"Nearest ($16\times16$)"),
        ("normal4", r"Normal one-pass ($4\times4$)"),
        ("hr", "HR target"),
    )
    fig, axes = plt.subplots(
        len(records),
        len(columns),
        figsize=(15.5, 2.75 * len(records)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_idx, record in enumerate(records):
        hr = record["hr"]
        out_hw = hr.shape[:2]
        for col_idx, (key, title) in enumerate(columns):
            field = record[key]
            if field.shape[:2] != out_hw:
                factor_y = out_hw[0] // field.shape[0]
                factor_x = out_hw[1] // field.shape[1]
                field = np.repeat(np.repeat(field, factor_y, axis=0), factor_x, axis=1)
            rgb = render_ipf_rgb(field, sym, ref_dir="Z")
            ax = axes[row_idx, col_idx]
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(title, fontsize=10, fontweight="semibold")
            if col_idx == 0:
                ax.set_ylabel(f"sample {record['sample_id']}", fontsize=10)
            metric = record["metric_by_stage"].get(key)
            if metric is not None:
                ax.text(
                    0.02,
                    0.02,
                    f"mean {metric['mean_deg']:.2f} deg\nF1 {metric['boundary_f1']:.3f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                    color="black",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.5},
                )
    fig.suptitle(
        f"{spec.label}: recursive reuse of the paper 4x4 checkpoint (seed 42)",
        fontsize=14,
        fontweight="semibold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_material(
    spec: MaterialSpec,
    sample_ids: list[int],
    out_dir: Path,
    device: torch.device,
    force: bool,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    config_path = spec.exp_dir / "config_new.json"
    cfg = load_and_prepare_config(config_path)
    checkpoint_path = _resolve_checkpoint(cfg, spec.exp_dir, "best_model.pt")
    model = _load_model_from_checkpoint(cfg, checkpoint_path, device=device).eval()
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(spec.symmetry)))

    material_dir = out_dir / spec.key
    fields_dir = material_dir / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    stage_errors: dict[str, list[np.ndarray]] = {}
    stage_counts: dict[str, list[tuple[int, int, int]]] = {}
    stage_rows: dict[str, list[dict[str, object]]] = {}

    for sample_id in sample_ids:
        stem = f"sample_{sample_id:06d}"
        hr = normalize_quat(np.load(spec.sample_dir / f"{stem}_hr.npy"))
        normal4 = normalize_quat(np.load(spec.sample_dir / f"{stem}_sr.npy"))
        if hr.shape[0] % 16 or hr.shape[1] % 16:
            raise ValueError(f"{spec.label} sample {sample_id} HR shape {hr.shape} is not 16-aligned")
        lr16 = hr[::16, ::16].copy()
        target4 = hr[::4, ::4].copy()
        pass1_path = fields_dir / f"{stem}_pass1.npy"
        recursive_path = fields_dir / f"{stem}_recursive.npy"
        if force or not (pass1_path.exists() and recursive_path.exists()):
            started = time.time()
            pass1 = run_model(model, lr16, device)
            recursive = run_model(model, pass1, device)
            np.save(pass1_path, pass1)
            np.save(recursive_path, recursive)
            print(
                f"{spec.label} sample {sample_id}: two passes in {time.time() - started:.1f}s",
                flush=True,
            )
        else:
            pass1 = normalize_quat(np.load(pass1_path))
            recursive = normalize_quat(np.load(recursive_path))
            print(f"{spec.label} sample {sample_id}: reused cached fields", flush=True)

        if pass1.shape != target4.shape or recursive.shape != hr.shape:
            raise ValueError(
                f"Recursive shape mismatch: pass1 {pass1.shape}/{target4.shape}, "
                f"pass2 {recursive.shape}/{hr.shape}"
            )
        nearest16 = nearest(lr16, 16)
        feedback_downsample = recursive[::4, ::4]
        comparisons = {
            "pass1": (pass1, target4),
            "feedback_consistency": (feedback_downsample, pass1),
            "recursive": (recursive, hr),
            "nearest16": (nearest16, hr),
            "normal4": (normal4, hr),
        }
        metric_by_stage: dict[str, dict[str, object]] = {}
        for stage, (pred, target) in comparisons.items():
            row, errors, counts = metric_row(
                material=spec.key,
                sample_id=sample_id,
                stage=stage,
                pred=pred,
                target=target,
                ops=ops,
            )
            all_rows.append(row)
            metric_by_stage[stage] = row
            stage_errors.setdefault(stage, []).append(errors)
            stage_counts.setdefault(stage, []).append(counts)
            stage_rows.setdefault(stage, []).append(row)

        records.append(
            {
                "sample_id": sample_id,
                "lr16": lr16,
                "pass1": pass1,
                "recursive": recursive,
                "nearest16": nearest16,
                "normal4": normal4,
                "hr": hr,
                "metric_by_stage": metric_by_stage,
            }
        )

    pooled = {
        stage: pooled_row(
            spec.key,
            stage,
            stage_rows[stage],
            stage_errors[stage],
            stage_counts[stage],
        )
        for stage in stage_rows
    }
    all_rows.extend(pooled.values())
    render_grid(spec, records, material_dir / "recursive_feedback_comparison.png")
    provenance: dict[str, object] = {
        "material": spec.key,
        "label": spec.label,
        "symmetry": spec.symmetry,
        "sample_ids": sample_ids,
        "config": str(config_path.relative_to(ROOT)),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "source_fields": str(spec.sample_dir.relative_to(ROOT)),
        "experiment": "HR[::16,::16] -> paper 4x4 model -> pass 1 -> same model -> pass 2",
        "pooled": pooled,
    }
    return all_rows, provenance


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the paper checkpoint and dictionary decoder.")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    provenance: dict[str, object] = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "device": str(device),
        "sample_ids": args.sample_ids,
        "note": "Analysis only; not integrated into the manuscript.",
        "materials": [],
    }
    for spec in SPECS:
        material_rows, material_provenance = evaluate_material(
            spec,
            args.sample_ids,
            args.out_dir,
            device,
            args.force,
        )
        rows.extend(material_rows)
        provenance["materials"].append(material_provenance)
        torch.cuda.empty_cache()

    fields = list(rows[0])
    with (args.out_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "results.json").write_text(json.dumps(provenance, indent=2) + "\n")

    print("\nPooled results", flush=True)
    for material in provenance["materials"]:
        print(material["label"], flush=True)
        for stage in ("pass1", "feedback_consistency", "recursive", "nearest16", "normal4"):
            row = material["pooled"][stage]
            print(
                f"  {stage:20s} mean={row['mean_deg']:.3f} median={row['median_deg']:.3f} "
                f"p90={row['p90_deg']:.3f} F1={row['boundary_f1']:.3f}",
                flush=True,
            )
    print(f"\nWrote {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
