#!/usr/bin/env python3
"""Render AAAI extended-data visual updates.

This script is intentionally paper-scoped. It assembles:
  1. Extended Fig. 3 with Open718 plus IN718 and Ti64 DIC held-out samples.
  2. A corrected HCP Ti64 DIC LR/SR/HR triptych for Extended Fig. 4.
  3. A zero-shot CoNi and Ti-Al all-method IPF-Z comparison.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.quat_ops import format_quaternions  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402
from visualization.ipf_render import add_ipf_key_panel, render_ipf_rgb  # noqa: E402

PAPER_DIR = ROOT / "Paper/202608_Umang_EBSD_SR_fwd/EBSD_SR_AAAI"
FIG_DIR = PAPER_DIR / "figs"
EVAL_DIR = PAPER_DIR / "evals"

NMI_FONT = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]

SCALE = 4

LEARNED_COLUMNS = [
    ("LR input", "lr"),
    ("Atindama", "atindama"),
    ("EDSR", "edsr"),
    ("HAN", "han"),
    ("RCAN", "rcan"),
    ("SAN", "san"),
    ("Q-RBSA", "qrbsa"),
    ("QEDSR", "qedsr"),
    ("SG-SRAN", "ocrp"),
    ("HR target", "hr"),
]

OPEN718_SOURCE = PAPER_DIR / "Open_718_Test_hr_x_block_0.npy"
OPEN718_TRIPLET_DIR = EVAL_DIR / "fig7_open718_current_direct_reynolds_seed42"
OPEN718_IPFZ_DIR = (
    ROOT
    / "analysis/out/patch_sample_comparison_all_methods_4x4_direct_reynolds"
    / "Open_718_Test_hr_x_block_0/boundary/ipfz"
)
OPEN718_CROPS = [
    ("Open718 crop 0", 0, 0, 128),
    ("Open718 crop 1", 70, 112, 128),
    ("Open718 crop 2", 150, 238, 128),
]
OPEN718_IMAGE_FILES = {
    "atindama": "atindama_inpainting_ipf_z.png",
    "edsr": "edsr_ipf_z.png",
    "han": "han_ipf_z.png",
    "rcan": "rcan_ipf_z.png",
    "san": "san_ipf_z.png",
    "qrbsa": "q-rbsa-adapted_ipf_z.png",
    "qedsr": "qedsr_ipf_z.png",
    "ocrp": "ocrp_ipf_z.png",
    "hr": "hr_ipf_z.png",
}

TI64_ROOT = ROOT / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train"
TI64_DIRS = {
    "atindama": TI64_ROOT
    / "atindama_inpainting_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "edsr": TI64_ROOT / "edsr_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "han": TI64_ROOT / "han_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "rcan": TI64_ROOT / "rcan_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "san": TI64_ROOT / "san_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "qrbsa": TI64_ROOT
    / "qrbsa_adapted_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "qedsr": TI64_ROOT / "qedsr_4x4_fresh_ti64_dic_mclean/inference/test_best/sr_quaternions",
    "ocrp": TI64_ROOT
    / "ocrp_direct_reynolds_isometric_l6_w5local_4x4_fresh_ti64_dic_mclean"
    / "inference/test_best/sr_quaternions",
}

IN718_ROOT = ROOT / "experiments/IN718"
IN718_DIRS = {
    "atindama": IN718_ROOT / "seed_runs/atindama_4x4_s42/inference/test/sr_quaternions",
    "edsr": IN718_ROOT / "seed_runs/edsr_4x4_s42/inference/test/sr_quaternions",
    "han": IN718_ROOT / "seed_runs/han_4x4_s42/inference/test/sr_quaternions",
    "rcan": IN718_ROOT / "seed_runs/rcan_4x4_s42/inference/test/sr_quaternions",
    "san": IN718_ROOT / "seed_runs/san_4x4_s42/inference/test/sr_quaternions",
    "qrbsa": IN718_ROOT / "seed_runs/qrbsa_4x4_s42/inference/test/sr_quaternions",
    "qedsr": IN718_ROOT / "seed_runs/qedsr_4x4_s42/inference/test/sr_quaternions",
    "ocrp": IN718_ROOT
    / "direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42"
    / "inference/test_best/sr_quaternions",
}

CONI_ROOT = ROOT / "experiments/Zero_shot_performance_CoNi_x250"
CONI_DIRS = {
    "atindama": CONI_ROOT / "learned_baselines_4x4/atindama_inpainting/sr_quaternions",
    "edsr": CONI_ROOT / "learned_baselines_4x4/edsr/sr_quaternions",
    "han": CONI_ROOT / "learned_baselines_4x4/han/sr_quaternions",
    "rcan": CONI_ROOT / "learned_baselines_4x4/rcan/sr_quaternions",
    "san": CONI_ROOT / "learned_baselines_4x4/san/sr_quaternions",
    "qrbsa": CONI_ROOT / "learned_baselines_4x4/qrbsaadapted/sr_quaternions",
    "qedsr": CONI_ROOT / "learned_baselines_4x4/qedsr/sr_quaternions",
    "ocrp": CONI_ROOT / "ocrp_direct_reynolds_isometric_l4_s42/inference/train_best/sr_quaternions",
}

TIAL_ROOT = ROOT / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train"
TIAL_DIRS = {
    "atindama": TIAL_ROOT / "atindama_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "edsr": TIAL_ROOT / "edsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "han": TIAL_ROOT / "han_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "rcan": TIAL_ROOT / "rcan_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "san": TIAL_ROOT / "san_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "qrbsa": TIAL_ROOT
    / "qrbsa_adapted_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "qedsr": TIAL_ROOT / "qedsr_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
    "ocrp": TIAL_ROOT / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/sr_quaternions",
}


@dataclass(frozen=True)
class RawDataset:
    name: str
    symmetry: str
    dirs: dict[str, Path]
    samples: tuple[int, ...]
    label_prefix: str


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": NMI_FONT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 6.0,
            "axes.titlesize": 6.8,
        }
    )


def _rgb01(arr: np.ndarray) -> np.ndarray:
    rgb = np.asarray(arr, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=-1)
    if rgb.shape[-1] > 3:
        rgb = rgb[..., :3]
    if rgb.size and float(np.nanmax(rgb)) > 1.5:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _load_rgb(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return _rgb01(plt.imread(str(path)))


def _load_quat(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    q = np.asarray(np.load(path), dtype=np.float32)
    if q.ndim != 3:
        raise ValueError(f"Expected rank-3 quaternion array, got {path}: {q.shape}")
    if q.shape[-1] == 4:
        return q
    if q.shape[0] == 4:
        return np.moveaxis(q, 0, -1).astype(np.float32, copy=False)
    raise ValueError(f"No quaternion axis found in {path}: {q.shape}")


def _format_quat(q: np.ndarray, sym) -> np.ndarray:
    return format_quaternions(
        q,
        normalize=True,
        hemisphere=True,
        reduce_fz=True,
        sym=sym,
        to_quat_first=False,
    )


def _ipf(q: np.ndarray, sym, ref_dir: str = "Z") -> np.ndarray:
    return _rgb01(render_ipf_rgb(_format_quat(q, sym), sym, ref_dir=ref_dir))


def _nearest_rgb_to_hw(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = rgb.shape[:2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    if th % h != 0 or tw % w != 0:
        raise ValueError(f"Cannot nearest-expand RGB shape {(h, w)} to {(th, tw)}")
    return np.repeat(np.repeat(rgb, th // h, axis=0), tw // w, axis=1)


def _crop(rgb: np.ndarray, y0: int, x0: int, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    y1 = int(y0) + int(side)
    x1 = int(x0) + int(side)
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError(f"Crop {(y0, x0, side)} exceeds image shape {(h, w)}")
    return rgb[int(y0) : y1, int(x0) : x1]


def _sample_stem(sample_id: int) -> str:
    return f"sample_{int(sample_id):06d}"


def _raw_panels(dataset: RawDataset, sample_id: int) -> list[tuple[str, np.ndarray]]:
    sym = resolve_symmetry(dataset.symmetry)
    ref_dir = dataset.dirs["ocrp"]
    stem = _sample_stem(sample_id)
    lr = _load_quat(ref_dir / f"{stem}_lr.npy")
    hr = _load_quat(ref_dir / f"{stem}_hr.npy")
    hr_hw = tuple(int(x) for x in hr.shape[:2])
    panels = [("LR input", _nearest_rgb_to_hw(_ipf(lr, sym), hr_hw))]

    for label, key in LEARNED_COLUMNS[1:-1]:
        sr = _load_quat(dataset.dirs[key] / f"{stem}_sr.npy")
        if tuple(sr.shape[:2]) != hr_hw:
            raise ValueError(f"{dataset.name} {key} shape {sr.shape} != HR {hr.shape}")
        panels.append((label, _ipf(sr, sym)))
    panels.append(("HR target", _ipf(hr, sym)))
    return panels


def _open718_lr_ipfz() -> np.ndarray:
    sym = resolve_symmetry("Oh")
    lr = _load_quat(OPEN718_TRIPLET_DIR / "lr.npy")
    hr = _load_quat(OPEN718_TRIPLET_DIR / "hr.npy")
    return _nearest_rgb_to_hw(_ipf(lr, sym), tuple(int(x) for x in hr.shape[:2]))


def _open718_panels(crop_spec: tuple[str, int, int, int]) -> list[tuple[str, np.ndarray]]:
    _name, y0, x0, side = crop_spec
    lr_full = _open718_lr_ipfz()
    panels = [("LR input", _crop(lr_full, y0, x0, side))]
    for label, key in LEARNED_COLUMNS[1:]:
        rgb = _load_rgb(OPEN718_IPFZ_DIR / OPEN718_IMAGE_FILES[key])
        panels.append((label, _crop(rgb, y0, x0, side)))
    return panels


def _open718_full_panels() -> list[tuple[str, np.ndarray]]:
    panels = [("LR input", _open718_lr_ipfz())]
    for label, key in LEARNED_COLUMNS[1:]:
        panels.append((label, _load_rgb(OPEN718_IPFZ_DIR / OPEN718_IMAGE_FILES[key])))
    return panels


def _style_panel(ax: plt.Axes, title: str | None, highlight: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(
            title,
            fontsize=6.4,
            pad=2.2,
            fontweight="semibold" if highlight else "regular",
        )


def _render_rows(
    *,
    rows: list[tuple[str, str, list[tuple[str, np.ndarray]]]],
    key_specs: list[tuple[str, int, int, str]],
    out_png: Path,
    suptitle: str | None,
    dpi: int = 520,
) -> dict[str, object]:
    n_rows = len(rows)
    n_cols = len(rows[0][2])
    title_extra = 0.42 if suptitle else 0.16
    fig = plt.figure(figsize=(1.02 * n_cols + 1.55, 0.96 * n_rows + title_extra), dpi=dpi)
    gs = fig.add_gridspec(
        n_rows,
        n_cols + 2,
        width_ratios=[0.56] + [1.0] * n_cols + [0.82],
        wspace=0.035,
        hspace=0.075,
    )

    for row_idx, (group_label, row_label, panels) in enumerate(rows):
        ax_label = fig.add_subplot(gs[row_idx, 0])
        ax_label.axis("off")
        ax_label.text(
            0.52,
            0.5,
            f"{group_label}\n{row_label}",
            ha="center",
            va="center",
            rotation=90,
            fontsize=6.6,
            fontweight="semibold",
        )
        for col_idx, (label, rgb) in enumerate(panels, start=1):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(rgb, interpolation="nearest", resample=False)
            _style_panel(ax, label if row_idx == 0 else None, highlight=(label == "SG-SRAN"))

    for title, start_row, end_row, symmetry in key_specs:
        add_ipf_key_panel(
            fig,
            gs[start_row:end_row, -1],
            resolve_symmetry(symmetry),
            title=title,
            title_fontsize=6.2,
            label_fontsize=5.4,
            title_height_ratio=0.18,
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=7.5, fontweight="semibold", y=0.996)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    return {"png": str(out_png), "pdf": str(out_pdf), "rows": len(rows), "columns": n_cols}


def _render_model_grid(
    *,
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    symmetry: str,
    out_png: Path,
    title: str | None,
    key_title: str,
    ocrp_label: str,
    dpi: int = 420,
) -> dict[str, object]:
    """Render a four-row all-method grid matching the original Ti64 panel style."""
    all_panels = []
    for _row_label, row_panels in rows:
        panels = []
        for label, rgb in row_panels:
            if label == "SG-SRAN":
                label = ocrp_label
            panels.append((label, rgb, label == ocrp_label))
        all_panels.append(panels)

    n_cols = len(all_panels[0])
    n_rows = len(rows)
    fig = plt.figure(figsize=(1.25 * n_cols + 1.15, 1.30 * n_rows + 0.25))
    gs = fig.add_gridspec(
        n_rows,
        n_cols + 1,
        width_ratios=[1.0] * n_cols + [0.88],
        wspace=0.025,
        hspace=0.075,
    )

    for row_idx, (row_label, _row_panels) in enumerate(rows):
        for col_idx, (panel_title, rgb, highlight) in enumerate(all_panels[row_idx]):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest", resample=False)
            _style_panel(ax, panel_title if row_idx == 0 else None, highlight=highlight)
            if col_idx == 0:
                ax.text(
                    -0.055,
                    0.5,
                    row_label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=9.0,
                    fontweight="semibold",
                    color="#111111",
                )

    add_ipf_key_panel(
        fig,
        gs[:, -1],
        resolve_symmetry(symmetry),
        title=key_title,
        title_fontsize=8.0,
        label_fontsize=6.8,
    )
    if title:
        fig.suptitle(title, fontsize=10.5, fontweight="semibold", y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    return {
        "png": str(out_png),
        "pdf": str(out_pdf),
        "rows": n_rows,
        "columns": n_cols,
        "symmetry": symmetry,
        "row_labels": [row_label for row_label, _ in rows],
    }


def render_extended_fig3() -> dict[str, object]:
    in718 = RawDataset(
        name="IN718",
        symmetry="Oh",
        dirs=IN718_DIRS,
        samples=(0, 1, 2),
        label_prefix="Test",
    )
    in718_rows = [("Open718", _open718_full_panels())]
    in718_rows.extend((f"Test {sample_id}", _raw_panels(in718, sample_id)) for sample_id in in718.samples)
    in718_out = FIG_DIR / "in718_direct_reynolds_model_comparison_ipfz.png"
    in718_meta = _render_model_grid(
        rows=in718_rows,
        symmetry="Oh",
        out_png=in718_out,
        title=None,
        key_title="FCC\nIPF-Z key",
        ocrp_label="SG-SRAN",
    )

    ti64 = RawDataset(
        name="Ti64 DIC",
        symmetry="D6h",
        dirs=TI64_DIRS,
        samples=(0, 1, 2, 3),
        label_prefix="Test",
    )
    ti64_rows = [(f"Test {sample_id}", _raw_panels(ti64, sample_id)) for sample_id in ti64.samples]
    ti64_out = FIG_DIR / "ti64_dic_model_comparison_ipfz.png"
    ti64_meta = _render_model_grid(
        rows=ti64_rows,
        symmetry="D6h",
        out_png=ti64_out,
        title=None,
        key_title="HCP\nIPF-Z key",
        ocrp_label="SG-SRAN",
    )
    return {
        "in718": {
            **in718_meta,
            "in718_root": str(IN718_ROOT),
            "open718_source": str(OPEN718_SOURCE),
            "open718_full_map_cache": str(OPEN718_IPFZ_DIR),
            "samples_after_open718": list(in718.samples),
            "columns": [label for label, _ in LEARNED_COLUMNS],
        },
        "ti64_dic": {
            **ti64_meta,
            "ti64_root": str(TI64_ROOT),
            "samples": list(ti64.samples),
            "columns": [label for label, _ in LEARNED_COLUMNS],
        },
    }


def _ipf_all(q: np.ndarray, sym) -> list[np.ndarray]:
    formatted = _format_quat(q, sym)
    return [_rgb01(rgb) for rgb in render_ipf_rgb(formatted, sym, ref_dir="ALL")]


def _ipfz_residual(sr: np.ndarray, hr: np.ndarray, sym) -> tuple[np.ndarray, float]:
    sr_z = _ipf(sr, sym, "Z")
    hr_z = _ipf(hr, sym, "Z")
    err = np.linalg.norm(hr_z - sr_z, axis=-1) / np.sqrt(3.0)
    finite = err[np.isfinite(err)]
    vmax = float(np.quantile(finite, 0.995)) if finite.size else 1.0
    vmax = float(np.clip(vmax, 0.05, 1.0))
    return plt.get_cmap("magma")(np.clip(err / vmax, 0.0, 1.0))[..., :3], vmax


def render_ti64_triptych() -> dict[str, object]:
    sym = resolve_symmetry("D6h")
    sr_dir = TI64_DIRS["ocrp"]
    sample_id = 0
    stem = _sample_stem(sample_id)
    lr = _load_quat(sr_dir / f"{stem}_lr.npy")
    sr = _load_quat(sr_dir / f"{stem}_sr.npy")
    hr = _load_quat(sr_dir / f"{stem}_hr.npy")

    lr_rgbs = [_nearest_rgb_to_hw(rgb, tuple(hr.shape[:2])) for rgb in _ipf_all(lr, sym)]
    sr_rgbs = _ipf_all(sr, sym)
    hr_rgbs = _ipf_all(hr, sym)
    residual, vmax = _ipfz_residual(sr, hr, sym)

    out_png = FIG_DIR / "main_4x4_Ti64DIC_lr_sr_hr_ipf.png"
    out_pdf = out_png.with_suffix(".pdf")
    fig = plt.figure(figsize=(6.90, 4.15), dpi=600, facecolor="white")
    gs = fig.add_gridspec(
        3,
        5,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.95],
        wspace=0.03,
        hspace=0.04,
        left=0.012,
        right=0.988,
        bottom=0.015,
        top=0.95,
    )

    row_titles = ["LR input", "SG-SRAN SR", "HR target"]
    col_titles = ["IPF-X", "IPF-Y", "IPF-Z"]
    for row_idx, rgbs in enumerate((lr_rgbs, sr_rgbs, hr_rgbs)):
        for col_idx, rgb in enumerate(rgbs):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(rgb, interpolation="nearest", resample=False)
            _style_panel(ax, col_titles[col_idx] if row_idx == 0 else None)
            if col_idx == 0:
                ax.text(
                    -0.035,
                    0.5,
                    row_titles[row_idx],
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=6.5,
                    fontweight="semibold",
                )

    ax_err = fig.add_subplot(gs[1, 3])
    ax_err.imshow(residual, interpolation="nearest", resample=False)
    _style_panel(ax_err, "IPF-Z\n|HR-SR|")
    add_ipf_key_panel(
        fig,
        gs[1, 4],
        sym,
        title="HCP IPF-Z\nkey",
        title_fontsize=6.4,
        label_fontsize=5.7,
        title_height_ratio=0.20,
    )
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    return {
        "png": str(out_png),
        "pdf": str(out_pdf),
        "source_dir": str(sr_dir),
        "sample_id": sample_id,
        "lr_shape": list(lr.shape),
        "sr_shape": list(sr.shape),
        "hr_shape": list(hr.shape),
        "ipfz_residual_vmax_995": vmax,
    }


def render_zero_shot() -> dict[str, object]:
    datasets = [
        RawDataset(
            name="CoNi zero-shot",
            symmetry="Oh",
            dirs=CONI_DIRS,
            samples=(0, 1, 2),
            label_prefix="sample",
        ),
        RawDataset(
            name="Ti-Al zero-shot",
            symmetry="D6h",
            dirs=TIAL_DIRS,
            samples=(0, 1, 2),
            label_prefix="sample",
        ),
    ]
    rows: list[tuple[str, str, list[tuple[str, np.ndarray]]]] = []
    for dataset in datasets:
        for sample_id in dataset.samples:
            rows.append((dataset.name, f"sample {sample_id}", _raw_panels(dataset, sample_id)))

    out_png = FIG_DIR / "extended_zero_shot_coni_tial_selected_ipfz.png"
    meta = _render_rows(
        rows=rows,
        key_specs=[
            ("FCC IPF-Z\nkey", 0, 3, "Oh"),
            ("HCP IPF-Z\nkey", 3, 6, "D6h"),
        ],
        out_png=out_png,
        suptitle=None,
    )
    meta.update(
        {
            "datasets": [
                {
                    "name": dataset.name,
                    "symmetry": dataset.symmetry,
                    "samples": list(dataset.samples),
                    "dirs": {key: str(path) for key, path in dataset.dirs.items()},
                }
                for dataset in datasets
            ],
            "columns": [label for label, _ in LEARNED_COLUMNS],
        }
    )
    return meta


def _validate() -> None:
    required = [
        OPEN718_SOURCE,
        OPEN718_TRIPLET_DIR / "lr.npy",
        OPEN718_TRIPLET_DIR / "hr.npy",
        FIG_DIR / "ti64_dic_model_comparison_ipfz.png",
    ]
    required.extend(OPEN718_IPFZ_DIR / fname for fname in OPEN718_IMAGE_FILES.values())
    for dirs in (TI64_DIRS, CONI_DIRS, TIAL_DIRS):
        ref = dirs["ocrp"]
        for sample_id in (0, 1, 2):
            stem = _sample_stem(sample_id)
            required.append(ref / f"{stem}_lr.npy")
            required.append(ref / f"{stem}_hr.npy")
            for path in dirs.values():
                required.append(path / f"{stem}_sr.npy")
    for sample_id in (0, 1, 2):
        stem = _sample_stem(sample_id)
        required.append(IN718_DIRS["ocrp"] / f"{stem}_lr.npy")
        required.append(IN718_DIRS["ocrp"] / f"{stem}_hr.npy")
        for path in IN718_DIRS.values():
            required.append(path / f"{stem}_sr.npy")
    for sample_id in (3,):
        stem = _sample_stem(sample_id)
        required.append(TI64_DIRS["ocrp"] / f"{stem}_lr.npy")
        required.append(TI64_DIRS["ocrp"] / f"{stem}_hr.npy")
        for path in TI64_DIRS.values():
            required.append(path / f"{stem}_sr.npy")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required figure inputs:\n" + "\n".join(missing[:80]))


def main() -> int:
    _set_style()
    _validate()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "extended_fig3": render_extended_fig3(),
        "extended_fig4_hcp_panel": render_ti64_triptych(),
        "zero_shot_visual": render_zero_shot(),
    }
    out_json = EVAL_DIR / "aaai_extended_visual_updates_provenance.json"
    out_json.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
