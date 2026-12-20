#!/usr/bin/env python3
"""Visualize a second 4x4 pass applied to the normal paper SR output.

The first pass is the saved seed-42 paper prediction from the standard LR
input.  The second pass feeds that prediction back through the same checkpoint,
producing a field four times finer than the measured HR grid.  Since no target
exists on that extra-fine grid, quantitative values describe consistency after
sampling the second pass back to the measured grid, not super-resolution
accuracy at the extra-fine resolution.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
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

from analysis.evaluate_recursive_output_feedback_4x4 import (  # noqa: E402
    SPECS,
    MaterialSpec,
    metric_row,
    nearest,
    normalize_quat,
    pooled_row,
)
from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from inference.infer_iso_embedding_sr_attn import (  # noqa: E402
    _flatten_quat_chw,
    _load_model_from_checkpoint,
    _resolve_checkpoint,
)
from training.config_utils import load_and_prepare_config  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--materials", nargs="+", choices=[x.key for x in SPECS], default=None)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--decode-chunk-size", type=int, default=65536)
    parser.add_argument(
        "--validate-decoder-only",
        action="store_true",
        help="Regenerate sample 0 from LR and compare with the saved paper SR field.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "analysis/out/standard_output_feedback_4x4_seed42",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def quaternion_sign_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dots, -1.0, 1.0)))


def run_model_chunked_decode(
    model: torch.nn.Module,
    q_hwc: np.ndarray,
    device: torch.device,
    *,
    decode_chunk_size: int,
) -> np.ndarray:
    """Run one full spatial pass and memory-bound the pointwise decoder.

    The production decoder averages its loss over every output pixel and every
    optimization start.  Each chunk therefore uses the full output-pixel count
    in that denominator, preserving the gradient scale of an unchunked decode.
    """
    q_tensor = torch.from_numpy(normalize_quat(q_hwc)).to(device=device, dtype=torch.float32)
    q_flat, shape = _flatten_quat_chw(q_tensor)
    with torch.no_grad():
        feat_lr = model.encode(q_flat)
        feat_hr, hr_shape = model._forward_sr_features(
            lr_quats=q_flat,
            feat_lr=feat_lr,
            lr_shape=shape,
            return_aux=False,
        )
    decoder = model._ensure_decoder()
    total_pixels = int(feat_hr.shape[0])
    pieces: list[torch.Tensor] = []
    chunk_starts = list(range(0, total_pixels, decode_chunk_size))
    for chunk_index, start in enumerate(chunk_starts, start=1):
        stop = min(int(feat_hr.shape[0]), start + decode_chunk_size)
        feat_target = feat_hr[start:stop].detach().to(
            decoder.table_feat.device,
            dtype=torch.float32,
        )
        bsz, cdim = feat_target.shape
        if cdim != decoder.target_dim:
            raise ValueError(
                f"Expected decoder target dim {decoder.target_dim}, got {cdim}"
            )

        with torch.no_grad():
            indices = decoder._nearest_seed_indices(feat_target)
            q0 = decoder.table_quats[indices]

        if decoder.steps == 0:
            q_best = q0[:, 0, :]
            q_best = q_best / torch.linalg.vector_norm(
                q_best, dim=-1, keepdim=True
            ).clamp_min(1.0e-12)
        else:
            num_starts = int(q0.shape[1])
            u = torch.nn.Parameter(q0.clone())
            optimizer = torch.optim.Adam([u], lr=decoder.lr)
            for _ in range(decoder.steps):
                optimizer.zero_grad(set_to_none=True)
                q = u / torch.linalg.vector_norm(
                    u, dim=-1, keepdim=True
                ).clamp_min(1.0e-12)
                feat_pred = decoder._encode_target_features(
                    q.reshape(bsz * num_starts, 4)
                ).reshape(bsz, num_starts, cdim)
                loss_per = (feat_pred - feat_target.unsqueeze(1)).pow(2).mean(dim=-1)
                loss = loss_per.sum() / float(total_pixels * num_starts)
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                q = u / torch.linalg.vector_norm(
                    u, dim=-1, keepdim=True
                ).clamp_min(1.0e-12)
                feat_pred = decoder._encode_target_features(
                    q.reshape(bsz * num_starts, 4)
                ).reshape(bsz, num_starts, cdim)
                loss_per = (feat_pred - feat_target.unsqueeze(1)).pow(2).mean(dim=-1)
                best_start = torch.argmin(loss_per, dim=1)
                batch_indices = torch.arange(bsz, device=feat_target.device)
                q_best = q[batch_indices, best_start]

        with torch.no_grad():
            q_best = model.reduce_to_fz(q_best)
        pieces.append(q_best.detach().cpu())
        print(
            f"    decoder chunk {chunk_index}/{len(chunk_starts)} "
            f"({start}:{stop})",
            flush=True,
        )
        del feat_target, q0, q_best
        torch.cuda.empty_cache()
    output = torch.cat(pieces, dim=0).numpy()
    return normalize_quat(output.reshape(int(hr_shape[0]), int(hr_shape[1]), 4))


def physical_crop(field: np.ndarray, fraction: float = 0.42) -> np.ndarray:
    height, width = field.shape[:2]
    crop_h = max(1, int(round(height * fraction)))
    crop_w = max(1, int(round(width * fraction)))
    y0 = (height - crop_h) // 2
    x0 = (width - crop_w) // 2
    return field[y0 : y0 + crop_h, x0 : x0 + crop_w]


def render_comparison(
    spec: MaterialSpec,
    records: list[dict[str, object]],
    out_path: Path,
    *,
    zoomed: bool,
) -> None:
    sym = resolve_symmetry(spec.symmetry)
    columns = (
        ("lr", r"Measured LR ($4\times4$ input)"),
        ("pass1", "Pass 1 (measured HR grid)"),
        ("pass2", "Pass 2 (4x finer than HR)"),
        ("hr", "Measured HR"),
    )
    fig, axes = plt.subplots(
        len(records),
        len(columns),
        figsize=(11.2, 2.85 * len(records)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_idx, record in enumerate(records):
        for col_idx, (key, title) in enumerate(columns):
            field = record[key]
            if zoomed:
                field = physical_crop(field)
            rgb = render_ipf_rgb(field, sym, ref_dir="Z")
            ax = axes[row_idx, col_idx]
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(title, fontsize=10, fontweight="semibold")
            if col_idx == 0:
                ax.set_ylabel(f"sample {record['sample_id']}", fontsize=10)
            if key == "pass1":
                metric = record["metrics"]["pass1_vs_hr"]
                text = f"vs HR: {metric['mean_deg']:.2f} deg\nF1 {metric['boundary_f1']:.3f}"
            elif key == "pass2":
                metric = record["metrics"]["pass2_sampled_vs_hr"]
                text = f"sampled to HR: {metric['mean_deg']:.2f} deg\nF1 {metric['boundary_f1']:.3f}"
            else:
                text = None
            if text:
                ax.text(
                    0.02,
                    0.02,
                    text,
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                    color="black",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.5},
                )
    qualifier = "central physical-region zoom" if zoomed else "full field"
    fig.suptitle(
        f"{spec.label}: feeding the normal 4x4 output back into the model ({qualifier})",
        fontsize=13.5,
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
    decode_chunk_size: int,
) -> dict[str, object]:
    cfg_path = spec.exp_dir / "config_new.json"
    cfg = load_and_prepare_config(cfg_path)
    checkpoint_path = _resolve_checkpoint(cfg, spec.exp_dir, "best_model.pt")
    model = _load_model_from_checkpoint(cfg, checkpoint_path, device=device).eval()
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(spec.symmetry)))

    material_dir = out_dir / spec.key
    fields_dir = material_dir / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    stage_rows: dict[str, list[dict[str, object]]] = {}
    stage_errors: dict[str, list[np.ndarray]] = {}
    stage_counts: dict[str, list[tuple[int, int, int]]] = {}

    for sample_id in sample_ids:
        stem = f"sample_{sample_id:06d}"
        lr = normalize_quat(np.load(spec.sample_dir / f"{stem}_lr.npy"))
        pass1 = normalize_quat(np.load(spec.sample_dir / f"{stem}_sr.npy"))
        hr = normalize_quat(np.load(spec.sample_dir / f"{stem}_hr.npy"))
        pass2_path = fields_dir / f"{stem}_pass2.npy"
        if force or not pass2_path.exists():
            started = time.time()
            pass2 = run_model_chunked_decode(
                model,
                pass1,
                device,
                decode_chunk_size=decode_chunk_size,
            )
            np.save(pass2_path, pass2)
            print(
                f"{spec.label} sample {sample_id}: feedback pass in {time.time() - started:.1f}s",
                flush=True,
            )
        else:
            pass2 = normalize_quat(np.load(pass2_path))
            print(f"{spec.label} sample {sample_id}: reused cached feedback field", flush=True)

        expected = (hr.shape[0] * 4, hr.shape[1] * 4, 4)
        if pass2.shape != expected:
            raise ValueError(f"Expected pass-2 shape {expected}, got {pass2.shape}")
        pass2_sampled = pass2[::4, ::4]
        comparisons = {
            "pass1_vs_hr": (pass1, hr),
            "pass2_sampled_vs_pass1": (pass2_sampled, pass1),
            "pass2_sampled_vs_hr": (pass2_sampled, hr),
            # This measures subpixel drift from a piecewise-constant extension of
            # measured HR; it is not accuracy on the unmeasured fine grid.
            "pass2_vs_nearest_hr": (pass2, nearest(hr, 4)),
        }
        metrics: dict[str, dict[str, object]] = {}
        for stage, (pred, target) in comparisons.items():
            row, errors, counts = metric_row(
                material=spec.key,
                sample_id=sample_id,
                stage=stage,
                pred=pred,
                target=target,
                ops=ops,
            )
            rows.append(row)
            metrics[stage] = row
            stage_rows.setdefault(stage, []).append(row)
            stage_errors.setdefault(stage, []).append(errors)
            stage_counts.setdefault(stage, []).append(counts)
        records.append(
            {
                "sample_id": sample_id,
                "lr": lr,
                "pass1": pass1,
                "pass2": pass2,
                "hr": hr,
                "metrics": metrics,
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
    rows.extend(pooled.values())
    fields = list(rows[0])
    with (material_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    render_comparison(spec, records, material_dir / "feedback_full_field.png", zoomed=False)
    render_comparison(spec, records, material_dir / "feedback_center_zoom.png", zoomed=True)
    result: dict[str, object] = {
        "material": spec.key,
        "label": spec.label,
        "symmetry": spec.symmetry,
        "sample_ids": sample_ids,
        "config": str(cfg_path.relative_to(ROOT)),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "source_fields": str(spec.sample_dir.relative_to(ROOT)),
        "protocol": "saved standard 4x4 SR output -> same 4x4 model -> field 4x finer than HR",
        "memory_bounded_inference": {
            "spatial_pass": "one full-field model pass",
            "decoder_chunk_size": int(decode_chunk_size),
            "note": (
                "Only the pointwise dictionary decoder is chunked; spatial context is unchanged. "
                "Each chunk retains the loss denominator of the full output field."
            ),
        },
        "metric_limit": (
            "No target exists on the pass-2 grid. Pass-2 metrics are consistency values after "
            "sampling back to HR, or drift from nearest-expanded HR, not fine-grid accuracy."
        ),
        "pooled": pooled,
    }
    (material_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate_decoder_chunking(
    spec: MaterialSpec,
    device: torch.device,
    decode_chunk_size: int,
) -> dict[str, float]:
    cfg = load_and_prepare_config(spec.exp_dir / "config_new.json")
    checkpoint_path = _resolve_checkpoint(cfg, spec.exp_dir, "best_model.pt")
    model = _load_model_from_checkpoint(cfg, checkpoint_path, device=device).eval()
    lr = normalize_quat(np.load(spec.sample_dir / "sample_000000_lr.npy"))
    saved = normalize_quat(np.load(spec.sample_dir / "sample_000000_sr.npy"))
    regenerated = run_model_chunked_decode(
        model,
        lr,
        device,
        decode_chunk_size=decode_chunk_size,
    )
    sign_angles = quaternion_sign_angle_deg(regenerated, saved)
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(spec.symmetry)))
    _, symmetry_angles, _ = metric_row(
        material=spec.key,
        sample_id=0,
        stage="decoder_validation",
        pred=regenerated,
        target=saved,
        ops=ops,
    )
    result = {
        "raw_mean_deg": float(np.mean(sign_angles)),
        "raw_max_deg": float(np.max(sign_angles)),
        "symmetry_mean_deg": float(np.mean(symmetry_angles)),
        "symmetry_max_deg": float(np.max(symmetry_angles)),
    }
    print(f"{spec.label} decoder validation: {json.dumps(result, sort_keys=True)}", flush=True)
    return result


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the paper checkpoint and dictionary decoder.")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    selected = set(args.materials or [x.key for x in SPECS])
    if args.validate_decoder_only:
        for spec in SPECS:
            if spec.key in selected:
                validate_decoder_chunking(spec, device, args.decode_chunk_size)
                torch.cuda.empty_cache()
        return 0

    results = []
    for spec in SPECS:
        if spec.key not in selected:
            continue
        results.append(
            evaluate_material(
                spec,
                args.sample_ids,
                args.out_dir,
                device,
                args.force,
                args.decode_chunk_size,
            )
        )
        torch.cuda.empty_cache()

    print("\nPooled consistency results", flush=True)
    for result in results:
        print(result["label"], flush=True)
        for stage in (
            "pass1_vs_hr",
            "pass2_sampled_vs_pass1",
            "pass2_sampled_vs_hr",
            "pass2_vs_nearest_hr",
        ):
            row = result["pooled"][stage]
            print(
                f"  {stage:26s} mean={row['mean_deg']:.3f} median={row['median_deg']:.3f} "
                f"p90={row['p90_deg']:.3f} F1={row['boundary_f1']:.3f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
