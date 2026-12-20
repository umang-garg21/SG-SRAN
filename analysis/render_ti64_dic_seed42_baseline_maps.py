#!/usr/bin/env python3
"""Render Ti64 DIC seed-42 all-baseline inference maps."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import matplotlib.pyplot as plt
import numpy as np
import torch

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
from utils.quat_ops import format_quaternions  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402
from visualization.ipf_render import add_ipf_key_panel, render_ipf_rgb  # noqa: E402


EXP_ROOT = ROOT / "experiments" / "Ti64_DIC_Mclean_fresh_4x4_full_Train"
REF_DIR = (
    EXP_ROOT
    / "ocrp_w5local_seed_runs"
    / "ocrp_direct_reynolds_isometric_l6_w5local_s42"
    / "inference"
    / "test_best"
    / "sr_quaternions"
)
OUT_DIR = ROOT / "analysis" / "out" / "ti64_dic_seed42_baseline_maps"

CLASSICAL_METHODS = ("Nearest", "Bicubic", "SLERP", "Symm-SLERP")
LEARNED_DIRS = OrderedDict(
    [
        ("Atindama", EXP_ROOT / "baseline_seed_runs/atindama_s42/inference/test_best/sr_quaternions"),
        ("EDSR", EXP_ROOT / "baseline_seed_runs/edsr_s42/inference/test_best/sr_quaternions"),
        ("QEDSR", EXP_ROOT / "baseline_seed_runs/qedsr_s42/inference/test_best/sr_quaternions"),
        ("Q-RBSA", EXP_ROOT / "baseline_seed_runs/qrbsa_s42/inference/test_best/sr_quaternions"),
        ("RCAN", EXP_ROOT / "baseline_seed_runs/rcan_s42/inference/test_best/sr_quaternions"),
        ("SAN", EXP_ROOT / "baseline_seed_runs/san_s42/inference/test_best/sr_quaternions"),
        ("HAN", EXP_ROOT / "baseline_seed_runs/han_s42/inference/test_best/sr_quaternions"),
        ("SG-SRAN", REF_DIR),
    ]
)
PANEL_ORDER = (
    "LR input",
    "Nearest",
    "Bicubic",
    "SLERP",
    "Symm-SLERP",
    "Atindama",
    "EDSR",
    "QEDSR",
    "Q-RBSA",
    "RCAN",
    "SAN",
    "HAN",
    "SG-SRAN",
    "HR target",
)


def _stem(sample_id: int) -> str:
    return f"sample_{sample_id:06d}"


def _hwc4(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3:
        raise ValueError(f"Expected rank-3 quaternion array, got {q.shape}")
    if q.shape[-1] == 4:
        return q
    if q.shape[0] == 4:
        return np.moveaxis(q, 0, -1).astype(np.float32, copy=False)
    raise ValueError(f"No quaternion axis found in {q.shape}")


def _fill_and_normalize(q: np.ndarray, eps: float = 1.0e-8) -> tuple[np.ndarray, np.ndarray]:
    q = _hwc4(q).astype(np.float64, copy=True)
    finite = np.isfinite(q).all(axis=-1)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    valid = np.logical_and(finite, norm[..., 0] > eps)
    if not np.all(valid):
        if not np.any(valid):
            q[...] = 0.0
            q[..., 0] = 1.0
            norm = np.ones_like(norm)
        else:
            from scipy import ndimage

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


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


def _misorientation_deg(sr: np.ndarray, hr: np.ndarray, ops: torch.Tensor, device: torch.device) -> np.ndarray:
    sr_q, sr_valid = _fill_and_normalize(sr)
    hr_q, hr_valid = _fill_and_normalize(hr)
    sr_t = torch.from_numpy(sr_q).to(device=device, dtype=torch.float64)
    hr_t = torch.from_numpy(hr_q).to(device=device, dtype=torch.float64)
    sr_t = _normalize_torch(sr_t)
    hr_t = _normalize_torch(hr_t)
    shape = sr_t.shape[:-1]
    sr_flat = sr_t.reshape(-1, 4)
    hr_flat = hr_t.reshape(-1, 4)
    equiv = _quat_mul(ops[:, None, :], hr_flat[None, :, :])
    dots = torch.abs((equiv * sr_flat[None, :, :]).sum(dim=-1))
    best = dots.amax(dim=0).clamp(0.0, 1.0)
    mis = torch.rad2deg(2.0 * torch.acos(best)).reshape(shape).cpu().numpy().astype(np.float32)
    mis[~np.logical_and(sr_valid, hr_valid)] = np.nan
    return mis


def _load(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return _hwc4(np.load(path))


def _configure_symmetry(symmetry_name: str, device: torch.device) -> tuple[object, torch.Tensor]:
    sym = resolve_symmetry(symmetry_name)
    sym_quats = proper_symmetry_quaternions(sym)
    anchor_eval.SYM = sym
    anchor_eval.SYM_QUATS = sym_quats
    anchor_eval._SLERP_SYM_OPS_4X4 = anchor_eval.make_symmetry_4x4(
        symmetry_name,
        device="cpu",
        dtype=torch.float32,
    )
    ops = torch.as_tensor(sym_quats, dtype=torch.float64, device=device).clone()
    ops[:, 1:] *= -1.0
    return sym, ops


def _classical_sr(method: str, lr: np.ndarray, hr_hw: tuple[int, int]) -> np.ndarray:
    if method == "Nearest":
        return anchor_eval.upsample_nn(lr, hr_hw)
    if method == "Bicubic":
        return anchor_eval.upsample_bicubic(lr, hr_hw)
    if method == "SLERP":
        return anchor_eval.upsample_slerp(lr, hr_hw)
    if method == "Symm-SLERP":
        return anchor_eval.upsample_symm_slerp(lr, hr_hw)
    raise KeyError(method)


def _ipfz(q: np.ndarray, sym: object) -> np.ndarray:
    q, _ = _fill_and_normalize(q)
    q = format_quaternions(
        q,
        normalize=True,
        hemisphere=True,
        reduce_fz=True,
        sym=sym,
        to_quat_first=False,
    )
    return render_ipf_rgb(q, sym, ref_dir="Z")


def _nearest_rgb_to_hw(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    if th % h != 0 or tw % w != 0:
        raise ValueError(f"Cannot nearest-expand RGB shape {(h, w)} to {(th, tw)}")
    return np.repeat(np.repeat(rgb, th // h, axis=0), tw // w, axis=1)


def _save_plain_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(rgb, 0.0, 1.0))


def _save_plain_error(path: Path, mis: np.ndarray, vmax: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
    ax.imshow(mis, cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _load_sample_fields(sample_id: int, sym: object, ops: torch.Tensor, device: torch.device) -> tuple[list[dict], dict]:
    stem = _stem(sample_id)
    lr = _load(REF_DIR / f"{stem}_lr.npy")
    hr = _load(REF_DIR / f"{stem}_hr.npy")
    hr_hw = tuple(int(x) for x in hr.shape[:2])

    field_by_name: dict[str, np.ndarray] = {
        "LR input": lr,
        "Nearest": _classical_sr("Nearest", lr, hr_hw),
        "Bicubic": _classical_sr("Bicubic", lr, hr_hw),
        "SLERP": _classical_sr("SLERP", lr, hr_hw),
        "Symm-SLERP": _classical_sr("Symm-SLERP", lr, hr_hw),
        "HR target": hr,
    }
    sources = {
        "LR input": str(REF_DIR / f"{stem}_lr.npy"),
        "Nearest": "computed from LR at render time",
        "Bicubic": "computed from LR at render time",
        "SLERP": "computed from LR at render time",
        "Symm-SLERP": "computed from LR at render time",
        "HR target": str(REF_DIR / f"{stem}_hr.npy"),
    }
    for label, sr_dir in LEARNED_DIRS.items():
        path = sr_dir / f"{stem}_sr.npy"
        field_by_name[label] = _load(path)
        sources[label] = str(path)

    panels = []
    for label in PANEL_ORDER:
        q = field_by_name[label]
        if label == "LR input":
            rgb = _nearest_rgb_to_hw(_ipfz(q, sym), hr_hw)
            mis = None
            mean = None
        elif label == "HR target":
            rgb = _ipfz(q, sym)
            mis = None
            mean = None
        else:
            rgb = _ipfz(q, sym)
            mis = _misorientation_deg(q, hr, ops, device)
            mean = float(np.nanmean(mis))
        panels.append(
            {
                "label": label,
                "rgb": rgb,
                "mis": mis,
                "mean_deg": mean,
                "source": sources[label],
                "shape": list(q.shape),
            }
        )

    metadata = {
        "dataset": "Ti64_DIC_Mclean_fresh_4x4_full_Train",
        "seed": 42,
        "sample_id": int(sample_id),
        "symmetry": "D6h",
        "reference_dir": str(REF_DIR),
        "hr_shape": list(hr.shape),
        "lr_shape": list(lr.shape),
        "panel_order": list(PANEL_ORDER),
        "sources": sources,
    }
    return panels, metadata


def render_ipfz_grid(panels: list[dict], sym: object, sample_id: int, out_path: Path, dpi: int) -> None:
    fig = plt.figure(figsize=(18.2, 6.1), dpi=dpi)
    gs = fig.add_gridspec(2, 8, width_ratios=[1] * 7 + [0.9], wspace=0.04, hspace=0.21)
    for idx, panel in enumerate(panels):
        row, col = divmod(idx, 7)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(panel["rgb"], interpolation="nearest", resample=False)
        ax.set_aspect("equal")
        ax.axis("off")
        label = panel["label"]
        if panel["mean_deg"] is None:
            title = label
        else:
            title = f"{label}\n{panel['mean_deg']:.2f} deg"
        ax.set_title(
            title,
            fontsize=11.0,
            fontweight="bold" if label in {"SG-SRAN", "HR target"} else "normal",
            pad=5,
        )
    add_ipf_key_panel(fig, gs[:, -1], sym, title="IPF-Z key\nD6h", title_fontsize=10.5, label_fontsize=9.0)
    fig.suptitle(
        f"Ti64 DIC seed 42, test sample {sample_id:06d}: IPF-Z inference maps",
        fontsize=14.5,
        y=1.015,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def render_error_grid(panels: list[dict], sample_id: int, out_path: Path, dpi: int, vmax: float) -> None:
    error_panels = [panel for panel in panels if panel["mis"] is not None]
    fig = plt.figure(figsize=(15.5, 6.2), dpi=dpi)
    gs = fig.add_gridspec(2, 7, width_ratios=[1] * 6 + [0.07], wspace=0.05, hspace=0.2)
    image = None
    for idx, panel in enumerate(error_panels):
        row, col = divmod(idx, 6)
        ax = fig.add_subplot(gs[row, col])
        image = ax.imshow(panel["mis"], cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{panel['label']}\nmean {panel['mean_deg']:.2f} deg", fontsize=10.5, pad=5)
    cax = fig.add_subplot(gs[:, -1])
    if image is not None:
        cb = fig.colorbar(image, cax=cax)
        cb.set_label(f"SR-HR misorientation (deg, clipped at {vmax:g})", fontsize=10.0)
        cb.ax.tick_params(labelsize=9)
    fig.suptitle(
        f"Ti64 DIC seed 42, test sample {sample_id:06d}: per-pixel SR-HR error maps",
        fontsize=14.0,
        y=1.015,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def render_sample(sample_id: int, args: argparse.Namespace, sym: object, ops: torch.Tensor, device: torch.device) -> dict:
    panels, metadata = _load_sample_fields(sample_id, sym, ops, device)
    stem = _stem(sample_id)
    sample_dir = args.out_dir / stem
    individual_dir = sample_dir / "individual_ipfz"
    error_dir = sample_dir / "individual_misorientation"

    for panel in panels:
        slug = panel["label"].lower().replace(" ", "_").replace("-", "_")
        _save_plain_rgb(individual_dir / f"{slug}_ipf_z.png", panel["rgb"])
        if panel["mis"] is not None:
            _save_plain_error(error_dir / f"{slug}_misorientation_deg.png", panel["mis"], args.error_vmax)

    ipfz_grid = args.out_dir / f"{stem}_ipfz_all_methods_grid.png"
    error_grid = args.out_dir / f"{stem}_misorientation_all_methods_grid.png"
    render_ipfz_grid(panels, sym, sample_id, ipfz_grid, args.dpi)
    render_error_grid(panels, sample_id, error_grid, args.dpi, args.error_vmax)

    metadata["outputs"] = {
        "ipfz_grid": str(ipfz_grid),
        "misorientation_grid": str(error_grid),
        "individual_ipfz_dir": str(individual_dir),
        "individual_misorientation_dir": str(error_dir),
    }
    metadata["per_method_mean_deg"] = {
        panel["label"]: panel["mean_deg"] for panel in panels if panel["mean_deg"] is not None
    }
    meta_path = sample_dir / "metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--error-vmax", type=float, default=60.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    sym, ops = _configure_symmetry("D6h", device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_metadata = []
    for sample_id in args.sample_ids:
        print(f"Rendering sample {sample_id:06d}", flush=True)
        all_metadata.append(render_sample(sample_id, args, sym, ops, device))

    summary = {
        "dataset": "Ti64_DIC_Mclean_fresh_4x4_full_Train",
        "seed": 42,
        "sample_ids": [int(sample_id) for sample_id in args.sample_ids],
        "out_dir": str(args.out_dir),
        "samples": all_metadata,
    }
    summary_path = args.out_dir / "ti64_dic_seed42_baseline_maps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
