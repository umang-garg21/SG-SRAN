#!/usr/bin/env python3
"""Compare legacy and SG-SRAN outputs for one BisQue quaternion input."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.quat_ops import format_quaternions
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry
from visualization.ipf_render import add_ipf_key_panel, render_ipf_rgb


def normalize(q: np.ndarray) -> np.ndarray:
    array = np.asarray(q, dtype=np.float64)
    if array.ndim != 3 or array.shape[-1] != 4:
        raise ValueError(f"Expected HxWx4 quaternion map, got {array.shape}")
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(array).all() or np.any(norm < 1e-10):
        raise ValueError("Quaternion map contains invalid values")
    array = array / norm
    return np.where(array[..., :1] < 0.0, -array, array)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def misorientation_deg(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = normalize(prediction)
    tgt = normalize(target)
    if pred.shape != tgt.shape:
        raise ValueError(f"Output shapes differ: {pred.shape} vs {tgt.shape}")
    pred_flat = pred.reshape(-1, 4)
    tgt_flat = tgt.reshape(-1, 4)
    ops = proper_symmetry_quaternions("D6h").astype(np.float64)
    ops[:, 1:] *= -1.0
    result = np.empty(pred_flat.shape[0], dtype=np.float64)
    for start in range(0, pred_flat.shape[0], 8192):
        stop = min(start + 8192, pred_flat.shape[0])
        equivalent = quat_mul(ops[:, None, :], tgt_flat[None, start:stop, :])
        dots = np.abs(np.sum(equivalent * pred_flat[None, start:stop, :], axis=-1))
        best = np.max(dots, axis=0).clip(0.0, 1.0)
        result[start:stop] = np.degrees(2.0 * np.arccos(best))
    return result.reshape(pred.shape[:2])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm_summary(q: np.ndarray) -> dict[str, float]:
    values = np.linalg.norm(np.asarray(q), axis=-1)
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
    }


def render_comparison(lr: np.ndarray, legacy: np.ndarray, new: np.ndarray, output: Path) -> None:
    symmetry = resolve_symmetry("D6h")
    arrays = [
        format_quaternions(q, normalize=True, hemisphere=True, reduce_fz=True, sym=symmetry)
        for q in (lr, legacy, new)
    ]
    images = [render_ipf_rgb(q, symmetry, ref_dir="Z") for q in arrays]
    titles = ["Input LR (34 x 112)", "Legacy HAN SR (136 x 448)", "SG-SRAN SR (136 x 448)"]

    fig = plt.figure(figsize=(12, 11), facecolor="white")
    grid = fig.add_gridspec(3, 2, width_ratios=(4.6, 1.8), hspace=0.30, wspace=0.18)
    for row, (image, title) in enumerate(zip(images, titles)):
        axis = fig.add_subplot(grid[row, 0])
        axis.imshow(image, interpolation="nearest", resample=False)
        axis.set_title(title, fontsize=13)
        axis.axis("off")
    add_ipf_key_panel(fig, grid[:, 1], symmetry, title="HCP IPF-Z Key")
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_difference(misorientation: np.ndarray, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    vmax = float(np.percentile(misorientation, 99))
    image = axes[0].imshow(misorientation, cmap="magma", vmin=0.0, vmax=max(vmax, 1e-6))
    axes[0].set_title("Legacy vs SG-SRAN HCP misorientation")
    axes[0].axis("off")
    fig.colorbar(image, ax=axes[0], label="degrees")
    axes[1].hist(misorientation.ravel(), bins=80, color="#2a6fbb")
    axes[1].set_xlabel("symmetry-aware misorientation (degrees)")
    axes[1].set_ylabel("pixels")
    axes[1].set_title("Per-pixel difference distribution")
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lr = np.load(args.input, allow_pickle=False)
    legacy = np.load(args.legacy, allow_pickle=False)
    new = np.load(args.new, allow_pickle=False)
    difference = misorientation_deg(new, legacy)

    percentiles = {str(p): float(np.percentile(difference, p)) for p in (50, 68, 90, 95, 99)}
    metrics = {
        "material": "HCP",
        "symmetry": "D6h",
        "scale": [4, 4],
        "input_shape": list(lr.shape),
        "legacy_output_shape": list(legacy.shape),
        "new_output_shape": list(new.shape),
        "input_norms": norm_summary(lr),
        "legacy_output_norms": norm_summary(legacy),
        "new_output_norms": norm_summary(new),
        "legacy_vs_new_misorientation_deg": {
            "mean": float(np.mean(difference)),
            "min": float(np.min(difference)),
            "max": float(np.max(difference)),
            "percentiles": percentiles,
        },
        "sha256": {
            "input": sha256(args.input),
            "legacy_output": sha256(args.legacy),
            "new_output": sha256(args.new),
        },
        "interpretation": (
            "This compares the two predictions to each other. Without a registered high-resolution "
            "ground truth for this resource, it does not determine which prediction is more accurate."
        ),
    }
    (args.output_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    render_comparison(lr, legacy, new, args.output_dir / "legacy_vs_sgsran_ipf.png")
    render_difference(difference, args.output_dir / "legacy_vs_sgsran_misorientation.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
