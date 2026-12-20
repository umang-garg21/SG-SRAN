#!/usr/bin/env python3
"""Render zero-shot IPF-Z all-method panels for the active NMI draft."""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(
    os.environ.get("QSR_PAPER_DIR", ROOT / "Paper/Submit_version_Umang")
).resolve()
FIG_DIR = PAPER_DIR / "figs"
OUT_DIR = PAPER_DIR / "evals/zero_shot_ipfz_all_methods"
EVAL_DIR = ROOT / "Paper/EBSD_SR_Nature_old/evals"

for path in (ROOT, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_anchorless_test_metrics as anchor_eval  # noqa: E402
from utils.quat_ops import format_quaternions  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402
from visualization.ipf_render import add_ipf_key_panel, render_ipf_rgb  # noqa: E402


CLASSICAL_METHODS = ("Nearest", "Bicubic", "SLERP", "Symm-SLERP")
METHODS = OrderedDict(
    [
        ("Atindama", "atindama"),
        ("Q-RBSA adapted", "qrbsa"),
        ("QEDSR", "qedsr"),
        ("EDSR", "edsr"),
        ("RCAN", "rcan"),
        ("SAN", "san"),
        ("HAN", "han"),
        ("SG-SRAN", "sgsran"),
    ]
)
PANEL_ORDER = ("LR input", *CLASSICAL_METHODS, *METHODS.keys(), "HR target")
PANEL_ROWS = (PANEL_ORDER[:7], PANEL_ORDER[7:])
TITLE_LABELS = {
    "LR input": "LR input",
    "Symm-SLERP": "Symm-SLERP",
    "Q-RBSA adapted": "Q-RBSA adapted",
    "SG-SRAN": "SG-SRAN",
    "HR target": "HR target",
}


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    panel_label: str
    caption_name: str
    symmetry_for_rendering: str
    key_label: str
    transfer_label: str
    sample_ids: tuple[int, ...]
    reference_dir: Path
    method_dirs: dict[str, Path]


def _specs() -> list[DatasetSpec]:
    coni_ref = (
        ROOT
        / "experiments/Zero_shot_performance_CoNi_x250"
        / "ocrp_direct_reynolds_isometric_l4_s42/inference/train_best/sr_quaternions"
    )
    coni_learned = ROOT / "experiments/Zero_shot_performance_CoNi_x250/learned_baselines_4x4"
    tial_root = ROOT / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train"
    tial_ref = (
        tial_root
        / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions"
    )
    return [
        DatasetSpec(
            key="O",
            panel_label="a",
            caption_name="CoNi",
            symmetry_for_rendering="Oh",
            key_label="FCC",
            transfer_label="IN718 -> CoNi",
            sample_ids=(5, 12),
            reference_dir=coni_ref,
            method_dirs={
                "Atindama": coni_learned / "atindama_inpainting/sr_quaternions",
                "Q-RBSA adapted": coni_learned / "qrbsaadapted/sr_quaternions",
                "QEDSR": coni_learned / "qedsr/sr_quaternions",
                "EDSR": coni_learned / "edsr/sr_quaternions",
                "RCAN": coni_learned / "rcan/sr_quaternions",
                "SAN": coni_learned / "san/sr_quaternions",
                "HAN": coni_learned / "han/sr_quaternions",
                "SG-SRAN": coni_ref,
            },
        ),
        DatasetSpec(
            key="D6",
            panel_label="b",
            caption_name="Ti-Al",
            symmetry_for_rendering="D6h",
            key_label="HCP",
            transfer_label="Ti64 -> Ti-Al",
            sample_ids=(5, 12),
            reference_dir=tial_ref,
            method_dirs={
                "Atindama": tial_root
                / "atindama_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "Q-RBSA adapted": tial_root
                / "qrbsa_adapted_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "QEDSR": tial_root
                / "qedsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "EDSR": tial_root
                / "edsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "RCAN": tial_root
                / "rcan_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "SAN": tial_root
                / "san_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "HAN": tial_root
                / "han_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
                "SG-SRAN": tial_ref,
            },
        ),
    ]


def _hwc4(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3:
        raise ValueError(f"Expected rank-3 quaternion array, got {q.shape}")
    if q.shape[-1] == 4:
        return q
    if q.shape[0] == 4:
        return np.moveaxis(q, 0, -1).astype(np.float32, copy=False)
    raise ValueError(f"Could not identify quaternion axis in {q.shape}")


def _load_quat(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return _hwc4(np.load(path))


def _stem(sample_id: int) -> str:
    return f"sample_{sample_id:06d}"


def _format_rgb(q: np.ndarray, sym) -> np.ndarray:
    q_fmt = format_quaternions(
        _hwc4(q),
        normalize=True,
        hemisphere=True,
        reduce_fz=True,
        sym=sym,
        to_quat_first=False,
    )
    return render_ipf_rgb(q_fmt, sym, ref_dir="Z")


def _nearest_rgb_to_hw(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    th, tw = target_hw
    if th % h or tw % w:
        raise ValueError(f"Cannot nearest-expand RGB {(h, w)} to {(th, tw)}")
    return np.repeat(np.repeat(rgb, th // h, axis=0), tw // w, axis=1)


def _configure_classical_symmetry(symmetry_name: str) -> None:
    sym = resolve_symmetry(symmetry_name)
    anchor_eval.SYM = sym
    anchor_eval.SYM_QUATS = proper_symmetry_quaternions(sym)
    anchor_eval._SLERP_SYM_OPS_4X4 = anchor_eval.make_symmetry_4x4(
        symmetry_name,
        device="cpu",
        dtype=torch.float32,
    )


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


def _sample_panels(spec: DatasetSpec, sample_id: int) -> tuple[dict[str, np.ndarray], dict]:
    sym = resolve_symmetry(spec.symmetry_for_rendering)
    _configure_classical_symmetry(spec.symmetry_for_rendering)
    stem = _stem(sample_id)
    lr_path = spec.reference_dir / f"{stem}_lr.npy"
    hr_path = spec.reference_dir / f"{stem}_hr.npy"
    lr = _load_quat(lr_path)
    hr = _load_quat(hr_path)
    hr_hw = tuple(int(v) for v in hr.shape[:2])

    panels: dict[str, np.ndarray] = {
        "LR input": _nearest_rgb_to_hw(_format_rgb(lr, sym), hr_hw),
    }
    sources = {
        "LR input": str(lr_path),
        "HR target": str(hr_path),
    }
    shapes = {
        "LR input": list(lr.shape),
        "HR target": list(hr.shape),
    }

    for method in CLASSICAL_METHODS:
        sr = _classical_sr(method, lr, hr_hw)
        panels[method] = _format_rgb(sr, sym)
        sources[method] = "computed from LR quaternion array during rendering"
        shapes[method] = list(sr.shape)

    for method in METHODS:
        sr_path = spec.method_dirs[method] / f"{stem}_sr.npy"
        sr = _load_quat(sr_path)
        if tuple(sr.shape[:2]) != hr_hw:
            raise ValueError(f"{method} sample {sample_id} shape {sr.shape} != HR {hr.shape}")
        panels[method] = _format_rgb(sr, sym)
        sources[method] = str(sr_path)
        shapes[method] = list(sr.shape)

    panels["HR target"] = _format_rgb(hr, sym)

    missing = [name for name in PANEL_ORDER if name not in panels]
    if missing:
        raise RuntimeError(f"Missing panels for {spec.key} sample {sample_id}: {missing}")

    meta = {
        "sample_id": int(sample_id),
        "lr_shape": list(lr.shape),
        "hr_shape": list(hr.shape),
        "sources": sources,
        "shapes": shapes,
    }
    return panels, meta


def _render_spec(spec: DatasetSpec, dpi: int = 320) -> tuple[Path, Path, dict]:
    rendered_rows: list[tuple[int, dict[str, np.ndarray]]] = []
    sample_meta: list[dict] = []
    for sample_id in spec.sample_ids:
        panels, meta = _sample_panels(spec, sample_id)
        rendered_rows.append((sample_id, panels))
        sample_meta.append(meta)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    n_samples = len(rendered_rows)
    n_method_rows = len(PANEL_ROWS)
    n_rows = n_samples * n_method_rows
    n_panels_per_row = len(PANEL_ROWS[0])
    if any(len(row) != n_panels_per_row for row in PANEL_ROWS):
        raise RuntimeError("All method rows must have the same number of panels")
    out_png = FIG_DIR / f"zero_shot_ipfz_all_methods_{spec.key}.png"
    out_pdf = FIG_DIR / f"zero_shot_ipfz_all_methods_{spec.key}.pdf"

    fig = plt.figure(figsize=(11.4, 6.0), dpi=dpi, facecolor="white")
    gs = fig.add_gridspec(
        n_rows,
        n_panels_per_row + 2,
        width_ratios=[0.34] + [1.0] * n_panels_per_row + [0.76],
        wspace=0.004,
        hspace=0.18,
    )
    fig.subplots_adjust(left=0.012, right=0.995, bottom=0.014, top=0.960)

    for sample_idx, (sample_id, panels) in enumerate(rendered_rows):
        first_row = sample_idx * n_method_rows
        ax_label = fig.add_subplot(gs[first_row : first_row + n_method_rows, 0])
        ax_label.axis("off")
        ax_label.text(
            0.5,
            0.5,
            f"s{sample_id:03d}",
            ha="center",
            va="center",
            rotation=90,
            fontsize=16.0,
            fontweight="bold",
            color="#111111",
        )
        for method_row_idx, labels in enumerate(PANEL_ROWS):
            row_idx = first_row + method_row_idx
            for col_idx, label in enumerate(labels, start=1):
                ax = fig.add_subplot(gs[row_idx, col_idx])
                ax.imshow(panels[label], interpolation="nearest", resample=False)
                ax.set_aspect("equal")
                ax.axis("off")
                if sample_idx == 0:
                    title = TITLE_LABELS.get(label, label)
                    weight = "bold" if label in {"SG-SRAN", "HR target"} else "normal"
                    ax.set_title(
                        title,
                        fontsize=9.8,
                        fontweight=weight,
                        pad=2.0,
                    )

    separator_y = 0.5 * (
        gs[n_method_rows - 1, 1].get_position(fig).y0
        + gs[n_method_rows, 1].get_position(fig).y1
    )
    fig.add_artist(
        plt.Line2D(
            [0.02, 0.905],
            [separator_y, separator_y],
            transform=fig.transFigure,
            color="#b8b8b8",
            linewidth=0.6,
        )
    )

    add_ipf_key_panel(
        fig,
        gs[:, -1],
        resolve_symmetry(spec.symmetry_for_rendering),
        title=f"IPF-Z\n{spec.key_label}",
        title_fontsize=12.5,
        label_fontsize=10.5,
        title_height_ratio=0.12,
    )

    for path in (out_png, out_pdf):
        fig.savefig(path, bbox_inches="tight", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)

    meta = {
        "panel_label": spec.panel_label,
        "caption_name": spec.caption_name,
        "transfer_label": spec.transfer_label,
        "symmetry_for_rendering": spec.symmetry_for_rendering,
        "ipf_key_label": spec.key_label,
        "sample_ids": list(spec.sample_ids),
        "panel_order": list(PANEL_ORDER),
        "panel_rows": [list(row) for row in PANEL_ROWS],
        "figure_png": str(out_png),
        "figure_pdf": str(out_pdf),
        "samples": sample_meta,
    }
    return out_png, out_pdf, meta


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for spec in _specs():
        png, pdf, meta = _render_spec(spec)
        summaries.append(meta)
        print(f"saved {png}")
        print(f"saved {pdf}")

    summary = {
        "description": "Zero-shot IPF-Z all-method panels for the active NMI draft.",
        "quaternion_display": "HWC wxyz arrays; normalized, hemisphere-aligned, symmetry-FZ-reduced before IPF-Z rendering.",
        "classical_methods": list(CLASSICAL_METHODS),
        "learned_methods": list(METHODS.keys()),
        "datasets": summaries,
    }
    summary_path = OUT_DIR / "zero_shot_ipfz_all_methods_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
