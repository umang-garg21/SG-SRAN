#!/usr/bin/env python3
"""Render Latest NMI Extended Data Fig. 3 from trained baseline outputs."""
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
from analysis.scale_bar_style import draw_boxed_scale_bar  # noqa: E402

PAPER_DIR = Path(
    os.environ.get("QSR_PAPER_DIR", ROOT / "Paper/Submit_version_Umang")
).resolve()
FIG_DIR = PAPER_DIR / "figs"
EVAL_DIR = PAPER_DIR / "evals"

NMI_FONT = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]

LEARNED_COLUMNS = [
    ("LR input", "lr"),
    ("Atindama", "atindama"),
    ("EDSR", "edsr"),
    ("HAN", "han"),
    ("RCAN", "rcan"),
    ("SAN", "san"),
    ("Q-RBSA", "qrbsa"),
    ("QEDSR", "qedsr"),
    ("SG-SRAN", "sg_sran"),
    ("HR target", "hr"),
]

OPEN718_TRIPLET_DIR = (
    ROOT
    / "Paper/202608_Umang_EBSD_SR_fwd/EBSD_SR_Nature/evals"
    / "fig7_open718_current_direct_reynolds_seed42"
)
OPEN718_IPFZ_DIR = (
    ROOT
    / "analysis/out/patch_sample_comparison_all_methods_4x4_direct_reynolds"
    / "Open_718_Test_hr_x_block_0/boundary/ipfz"
)
OPEN718_IMAGE_FILES = {
    "atindama": "atindama_inpainting_ipf_z.png",
    "edsr": "edsr_ipf_z.png",
    "han": "han_ipf_z.png",
    "rcan": "rcan_ipf_z.png",
    "san": "san_ipf_z.png",
    "qrbsa": "q-rbsa-adapted_ipf_z.png",
    "qedsr": "qedsr_ipf_z.png",
    "sg_sran": "ocrp_ipf_z.png",
    "hr": "hr_ipf_z.png",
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
    "sg_sran": (
        IN718_ROOT
        / "direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42"
        / "inference/test_best/sr_quaternions"
    ),
}

TI64_ROOT = ROOT / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train"
TI64_DIRS = {
    "atindama": TI64_ROOT / "baseline_seed_runs/atindama_s42/inference/test_best/sr_quaternions",
    "edsr": TI64_ROOT / "baseline_seed_runs/edsr_s42/inference/test_best/sr_quaternions",
    "han": TI64_ROOT / "baseline_seed_runs/han_s42/inference/test_best/sr_quaternions",
    "rcan": TI64_ROOT / "baseline_seed_runs/rcan_s42/inference/test_best/sr_quaternions",
    "san": TI64_ROOT / "baseline_seed_runs/san_s42/inference/test_best/sr_quaternions",
    "qrbsa": TI64_ROOT / "baseline_seed_runs/qrbsa_s42/inference/test_best/sr_quaternions",
    "qedsr": TI64_ROOT / "baseline_seed_runs/qedsr_s42/inference/test_best/sr_quaternions",
    "sg_sran": (
        TI64_ROOT
        / "ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42"
        / "inference/test_best/sr_quaternions"
    ),
}


@dataclass(frozen=True)
class RawDataset:
    name: str
    symmetry: str
    dirs: dict[str, Path]
    samples: tuple[int, ...]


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


def _center_crop_to_square(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return rgb[y0 : y0 + side, x0 : x0 + side]


def _sample_stem(sample_id: int) -> str:
    return f"sample_{int(sample_id):06d}"


def _open718_lr_ipfz() -> np.ndarray:
    sym = resolve_symmetry("Oh")
    lr = _load_quat(OPEN718_TRIPLET_DIR / "lr.npy")
    hr = _load_quat(OPEN718_TRIPLET_DIR / "hr.npy")
    return _nearest_rgb_to_hw(_ipf(lr, sym), tuple(int(x) for x in hr.shape[:2]))


def _open718_panels() -> list[tuple[str, np.ndarray]]:
    panels = [("LR input", _center_crop_to_square(_open718_lr_ipfz()))]
    for label, key in LEARNED_COLUMNS[1:]:
        panels.append((label, _center_crop_to_square(_load_rgb(OPEN718_IPFZ_DIR / OPEN718_IMAGE_FILES[key]))))
    return panels


def _raw_panels(dataset: RawDataset, sample_id: int) -> list[tuple[str, np.ndarray]]:
    sym = resolve_symmetry(dataset.symmetry)
    ref_dir = dataset.dirs["sg_sran"]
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


def _draw_scale_bar(
    ax: plt.Axes,
    rgb: np.ndarray,
    *,
    microns: float,
    microns_per_pixel: float,
    label: str,
) -> None:
    draw_boxed_scale_bar(
        ax,
        rgb.shape,
        microns=microns,
        microns_per_pixel=microns_per_pixel,
        label=label,
        position="lower right",
        fontsize=8.0,
    )


def _render_model_grid(
    *,
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    symmetry: str,
    out_png: Path,
    key_title: str,
    scale_bar: dict[str, object] | None = None,
    dpi: int = 420,
) -> dict[str, object]:
    n_cols = len(rows[0][1])
    n_rows = len(rows)
    fig = plt.figure(figsize=(1.25 * n_cols + 1.15, 1.30 * n_rows + 0.25))
    gs = fig.add_gridspec(
        n_rows,
        n_cols + 1,
        width_ratios=[1.0] * n_cols + [0.88],
        wspace=0.025,
        hspace=0.075,
    )

    for row_idx, (row_label, row_panels) in enumerate(rows):
        for col_idx, (panel_title, rgb) in enumerate(row_panels):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest", resample=False)
            _style_panel(
                ax,
                panel_title if row_idx == 0 else None,
                highlight=(panel_title == "SG-SRAN"),
            )
            if scale_bar and row_idx == int(scale_bar["row"]) and col_idx == int(scale_bar["col"]):
                _draw_scale_bar(
                    ax,
                    rgb,
                    microns=float(scale_bar["microns"]),
                    microns_per_pixel=float(scale_bar["microns_per_pixel"]),
                    label=str(scale_bar["label"]),
                )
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
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    return {
        "png": str(out_png),
        "pdf": str(out_pdf),
        "rows": n_rows,
        "columns": [label for label, _ in LEARNED_COLUMNS],
        "symmetry": symmetry,
        "row_labels": [label for label, _ in rows],
        "scale_bar": scale_bar,
    }


def render() -> dict[str, object]:
    _set_style()
    in718 = RawDataset(
        name="IN718",
        symmetry="Oh",
        dirs=IN718_DIRS,
        samples=(1, 2, 3),
    )
    in718_rows = [("Test 0", _open718_panels())]
    in718_rows.extend((f"Test {sample_id}", _raw_panels(in718, sample_id)) for sample_id in in718.samples)
    in718_meta = _render_model_grid(
        rows=in718_rows,
        symmetry="Oh",
        out_png=FIG_DIR / "in718_direct_reynolds_model_comparison_ipfz.png",
        key_title="FCC\nIPF-Z key",
        scale_bar={
            "row": 0,
            "col": 9,
            "microns": 50.0,
            "microns_per_pixel": 1.0,
            "label": r"50 $\mu$m",
        },
    )

    ti64 = RawDataset(
        name="Ti64",
        symmetry="D6h",
        dirs=TI64_DIRS,
        samples=(0, 1, 2, 3),
    )
    ti64_rows = [(f"Test {sample_id}", _raw_panels(ti64, sample_id)) for sample_id in ti64.samples]
    ti64_meta = _render_model_grid(
        rows=ti64_rows,
        symmetry="D6h",
        out_png=FIG_DIR / "ti64_dic_model_comparison_ipfz.png",
        key_title="HCP\nIPF-Z key",
        scale_bar={
            "row": 0,
            "col": 9,
            "microns": 50.0,
            "microns_per_pixel": 0.6,
            "label": r"50 $\mu$m",
        },
    )

    metadata = {
        "purpose": "Latest NMI Extended Data Fig. 3 trained-baseline visual comparison",
        "paper_dir": str(PAPER_DIR),
        "open718_triplet_dir": str(OPEN718_TRIPLET_DIR),
        "open718_ipfz_cache": str(OPEN718_IPFZ_DIR),
        "open718_first_row_crop": "center crop to square aspect ratio to match held-out IN718 test samples; labelled Test 0 in the figure",
        "in718": {
            **in718_meta,
            "root": str(IN718_ROOT),
            "dirs": {key: str(path) for key, path in IN718_DIRS.items()},
            "samples_after_open718": list(in718.samples),
        },
        "ti64_dic": {
            **ti64_meta,
            "root": str(TI64_ROOT),
            "dirs": {key: str(path) for key, path in TI64_DIRS.items()},
            "samples": list(ti64.samples),
        },
        "note": "Ti64 learned panels use trained seed-42 baseline_seed_runs and SG-SRAN seed-42 outputs, not zero-shot outputs.",
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "extended_fig3_trained_baselines_provenance.json"
    out_json.write_text(json.dumps(metadata, indent=2) + "\n")
    metadata["provenance_json"] = str(out_json)
    return metadata


def main() -> None:
    metadata = render()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
