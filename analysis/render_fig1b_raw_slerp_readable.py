"""Regenerate Fig. 1b raw-SLERP source panels with readable text.

The original Fig. 1b raw SLERP panels came from the sibling notebook
``Reynolds-QSR_4x1/analysis/open_718_blue_grain_zone_slerp.ipynb``. That
notebook had ``PAIR_SELECT_SEED=None``, so rerunning it can select a different
adjacent pair. This script uses the exact stored pair from the notebook output
and only changes the rendering font sizes.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")


PAPER_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = Path(
    "/data/home/umang/Materials/Reynolds-QSR_4x1/analysis/"
    "open_718_blue_grain_zone_slerp.ipynb"
)
SOURCE_REPO = Path("/data/home/umang/Materials/Reynolds-QSR_4x1")
OUT_DIR = PAPER_ROOT / "analysis" / "out" / "fig1b_raw_slerp_readable"

PAPER_FIGURES = [
    PAPER_ROOT
    / "Paper"
    / "202608_Umang_EBSD_SR_fwd"
    / "EBSD_SR_AAAI"
    / "figs"
    / "SR_issue_illustrated.png",
    PAPER_ROOT
    / "Paper"
    / "202608_Umang_EBSD_SR_AAAI"
    / "EBSD_SR_Nature_NMI"
    / "figs"
    / "SR_issue_illustrated.png",
]

# White panel boxes in the 4074 x 2021 AAAI composite. These are the raw SLERP
# Rodrigues, IPF-triangle, and IPF-color-strip panels inside Fig. 1b.
FIG1B_BOXES = {
    "raw_rodrigues_readable.png": (103, 977, 1243, 2019),
    "raw_ipf_readable.png": (1333, 983, 2155, 1682),
    "raw_color_strip_readable.png": (1291, 1788, 2474, 1994),
}

STORED_PAIR = {
    "naive_deg": 90.03691539443233,
    "sym_deg": 0.6790390134434052,
    "q0_wxyz": [
        0.8698284541570769,
        0.3602837587192081,
        0.32440092844771923,
        0.09142270595496059,
    ],
    "q1_raw_wxyz": [
        0.8707138935189294,
        -0.35884612436494456,
        0.29058777425791016,
        -0.1692498747804535,
    ],
    "q1_best_equivalent_wxyz": [
        0.8694302265215399,
        0.361945170639613,
        0.3251543198799067,
        0.08579885153544126,
    ],
}


def patched_notebook_setup() -> str:
    nb = json.loads(NOTEBOOK.read_text(errors="ignore"))
    src = "".join(nb["cells"][1]["source"])
    src = src.replace(
        "REPO_ROOT = find_repo_root()",
        f'REPO_ROOT = Path("{SOURCE_REPO}")',
    )
    src = src.replace(
        'OUTPUT_DIR = REPO_ROOT / "outputs" / "notebooks" / "open_718_blue_grain_zone_slerp"',
        f'OUTPUT_DIR = Path("{OUT_DIR}")',
    )
    src = src.replace("PLOT_DPI = 220", "PLOT_DPI = 360")
    src = src.replace(
        "PLOT_DPI = 360\n",
        """PLOT_DPI = 360
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
})
""",
    )
    src = src.replace("fontsize=8", "fontsize=12")
    src = src.replace(
        '"background = IPF-Z map (SO3 Fibonacci sample)\\nline + dots = SLERP interpolation path\\nred X = interpolation inputs"',
        '"IPF-Z background\\nSLERP path\\nred X inputs"',
    )
    src = src.replace(
        "        ax.set_title(title)\n",
        """        for text in getattr(ax, "texts", []):
            text.set_fontsize(14)
        ax.tick_params(axis="both", labelsize=13, pad=3)
        ax.set_title(title, fontsize=16, pad=10)
""",
    )
    src = src.replace(
        "    ax.set_title(title)\n    save_figure(fig, filename)\n    return fig\n",
        """    if projection_lower == "ipf":
        fig.subplots_adjust(top=0.78)
        ax.set_title(title, fontsize=16, pad=30)
    else:
        ax.set_title(title, fontsize=16, pad=8)
    save_figure(fig, filename)
    return fig
""",
    )
    src = src.replace(
        "    ax.set_title(title)\n",
        '    ax.set_title(title, fontsize=16, pad=8)\n',
    )
    src = src.replace(
        "fig, ax = plt.subplots(figsize=(10, 1.0))",
        "fig, ax = plt.subplots(figsize=(10, 1.15))",
    )
    src = src.replace(
        'ax.set_xticklabels(["t=0", "mid", "t=1"])',
        'ax.set_xticklabels(["t=0", "mid", "t=1"], fontsize=14)',
    )
    return src


def run_renderer() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ns: dict[str, object] = {"__name__": "__fig1b_readable__"}
    exec(compile(patched_notebook_setup(), str(NOTEBOOK), "exec"), ns)

    q0 = np.asarray(STORED_PAIR["q0_wxyz"], dtype=np.float64)
    q1 = np.asarray(STORED_PAIR["q1_raw_wxyz"], dtype=np.float64)
    q1_best = np.asarray(STORED_PAIR["q1_best_equivalent_wxyz"], dtype=np.float64)

    quat_conjugate = ns["quat_conjugate"]
    slerp_pair = ns["slerp_pair"]
    path_colors = ns["path_colors"]
    zone_ids_for_path = ns["zone_ids_for_path"]
    plot_path_projection = ns["plot_path_projection"]
    display_color_strip = ns["display_color_strip"]
    Orientation = ns["Orientation"]
    SYM = ns["SYM"]
    plt = ns["plt"]

    q0_orix = quat_conjugate(q0)
    q1_orix = quat_conjugate(q1)
    q1_best_orix = quat_conjugate(q1_best)

    path_raw_q = slerp_pair(q0_orix, q1_orix, n_steps=int(ns["SLERP_STEPS"]))
    path_sym_q = slerp_pair(q0_orix, q1_best_orix, n_steps=int(ns["SLERP_STEPS"]))
    path_raw = Orientation(path_raw_q, symmetry=SYM.Oh)
    path_sym = Orientation(path_sym_q, symmetry=SYM.Oh)
    colors_raw = path_colors(path_raw_q)
    colors_sym = path_colors(path_sym_q)

    plot_path_projection(
        path_raw,
        colors_raw,
        projection="rodrigues",
        title=f"Raw SLERP in Rodrigues-Frank space | naive={STORED_PAIR['naive_deg']:.2f} deg",
        filename="raw_rodrigues_readable.png",
        zone_ids=zone_ids_for_path(path_raw_q),
    )
    plt.close("all")
    plot_path_projection(
        path_raw,
        colors_raw,
        projection="ipf",
        title=f"Raw SLERP in IPF-Z | naive={STORED_PAIR['naive_deg']:.2f} deg",
        filename="raw_ipf_readable.png",
    )
    plt.close("all")
    display_color_strip(
        colors_raw,
        "Raw SLERP: IPF color strip",
        "raw_color_strip_readable.png",
    )
    plt.close("all")

    # Also render the symmetry-aware counterparts for consistency/debugging, even
    # though the paper composite only uses the raw-SLERP trio.
    plot_path_projection(
        path_sym,
        colors_sym,
        projection="rodrigues",
        title=f"Symmetry-aware SLERP in Rodrigues-Frank space | FCC-aware={STORED_PAIR['sym_deg']:.2f} deg",
        filename="sym_rodrigues_readable.png",
        zone_ids=zone_ids_for_path(path_sym_q),
    )
    plt.close("all")
    plot_path_projection(
        path_sym,
        colors_sym,
        projection="ipf",
        title=f"Symmetry-aware SLERP in IPF-Z | FCC-aware={STORED_PAIR['sym_deg']:.2f} deg",
        filename="sym_ipf_readable.png",
    )
    plt.close("all")
    display_color_strip(
        colors_sym,
        "Symmetry-aware SLERP: IPF color strip",
        "sym_color_strip_readable.png",
    )
    plt.close("all")


def paste_contained(canvas: Image.Image, panel: Image.Image, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    width = x1 - x0
    height = y1 - y0
    panel = panel.convert("RGBA")
    panel.thumbnail((width, height), Image.Resampling.LANCZOS)
    background = Image.new("RGBA", (width, height), "white")
    px = (width - panel.width) // 2
    py = (height - panel.height) // 2
    background.alpha_composite(panel, (px, py))
    canvas.alpha_composite(background, (x0, y0))


def update_paper_figures() -> None:
    for figure_path in PAPER_FIGURES:
        if not figure_path.exists():
            continue
        backup = figure_path.with_suffix(".before_fig1b_readable_text.png")
        if not backup.exists():
            shutil.copy2(figure_path, backup)
        canvas = Image.open(figure_path).convert("RGBA")
        if canvas.size != (4074, 2021):
            raise ValueError(f"Unexpected figure size for {figure_path}: {canvas.size}")
        for filename, box in FIG1B_BOXES.items():
            paste_contained(canvas, Image.open(OUT_DIR / filename), box)
        canvas.save(figure_path)


def main() -> None:
    run_renderer()
    update_paper_figures()
    print(f"wrote readable raw SLERP panels to {OUT_DIR}")
    for figure_path in PAPER_FIGURES:
        if figure_path.exists():
            print(f"updated {figure_path}")


if __name__ == "__main__":
    main()
