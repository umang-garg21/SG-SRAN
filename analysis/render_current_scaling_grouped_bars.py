#!/usr/bin/env python3
"""Render Extended Data Fig. 7 as grouped metric bars by dataset and scale."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "Paper/Latest_EBSD_SR_Nature_NMI"
CSV_PATH = PAPER_DIR / "evals/current_scaling_20260717.csv"
BAR_AUDIT_CSV = PAPER_DIR / "evals/current_scaling_barplot_values_20260720.csv"
BAR_AUDIT_JSON = PAPER_DIR / "evals/current_scaling_barplot_values_20260720.json"
FIG_DIR = PAPER_DIR / "figs"

DATASETS = [
    ("IN718", "IN718", "IN718 (FCC, $O$)", 147),
    ("Ti64 DIC", "Ti64 DIC", "Ti-6Al-4V (HCP, proper $D_6$)", 72),
]
SCALES = ["2x2", "4x4", "8x8"]
METHODS = [
    "Nearest",
    "Bicubic",
    "SLERP",
    "Symm-SLERP",
    "Atindama",
    "Q-RBSA",
    "QEDSR",
    "EDSR",
    "RCAN",
    "SAN",
    "HAN",
    "SG-SRAN",
]
METRICS = [
    ("mis_median_deg", "Median error\nscore", False),
    ("psnr_ipf_xyz_db", "PSNR (dB)", True),
    ("ssim_ipf_xyz", "SSIM", True),
    ("boundary_f1", "Boundary F1", True),
    ("composition_f1", "Comp. F1", True),
]

# Global fixed normalization anchors (min, max), identical across every
# dataset-scale subplot. Using constants instead of per-subplot data min/max
# makes bar heights comparable across scales and prevents the worst method from
# being pinned to exactly 0 (which rendered it as an invisible zero-height bar).
# Metrics are oriented so higher bars = better inside score_metric().
FIXED_ANCHORS = {
    # PSNR has no finite theoretical maximum; 0 dB is the absolute floor
    # (RMS error == full dynamic range) and 25 dB is a fixed ceiling just above
    # the best observed value (~23.9 dB).
    "psnr_ipf_xyz_db": (0.0, 25.0),
    # Already defined on [0, 1] with meaningful endpoints; do not renormalize.
    "ssim_ipf_xyz": (0.0, 1.0),
    "boundary_f1": (0.0, 1.0),
    "composition_f1": (0.0, 1.0),
}
# Median misorientation is scored on a LOG scale between fixed anchors, because a
# linear [0 deg, covering radius] map compresses all sub-degree-to-few-degree
# errors into a thin band near 1. Anchors: best = 0.2 deg (near the EBSD
# orientation-noise floor; log needs a positive lower bound), worst = symmetry
# covering radius (largest possible disorientation, from the operators in
# symmetry_groups/: cubic O ~= 62.8 deg, hexagonal D6h ~= 93.8 deg).
MIS_MAX_DEG = {"IN718": 62.8, "Ti64 DIC": 93.8}
MIS_MIN_DEG = 0.2
LOG_METRICS = {"mis_median_deg"}


COLORS = {
    "Nearest": "#b8bec7",
    "Bicubic": "#8d98a7",
    "SLERP": "#6f7b8b",
    "Symm-SLERP": "#4b5563",
    "Atindama": "#d8b365",
    "Q-RBSA": "#80cdc1",
    "QEDSR": "#4f8bc9",
    "EDSR": "#1f5f9b",
    "RCAN": "#c65a5a",
    "SAN": "#b07aa1",
    "HAN": "#7b6bb3",
    "SG-SRAN": "#111111",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 17,
            "axes.titlesize": 19,
            "axes.labelsize": 18,
            "xtick.labelsize": 11,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#d8dce2",
            "grid.linewidth": 1.0,
            "grid.alpha": 0.72,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def read_rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_bar_audit(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "dataset",
        "task",
        "scale",
        "method",
        "metric_key",
        "metric_label",
        "higher_is_better",
        "raw_value",
        "normalized_bar_score",
    ]
    BAR_AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with BAR_AUDIT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    BAR_AUDIT_JSON.write_text(
        json.dumps(
            {
                "source_csv": str(CSV_PATH),
                "normalization": (
                    "Each metric is normalized to [0, 1] against fixed physical anchors "
                    "rather than subplot-wise min-max ranges, oriented so higher is better. "
                    "Median misorientation is inverted with a LOG-scaled map between [0.2 deg, "
                    "symmetry covering radius] (IN718 62.8 deg, Ti-6Al-4V 93.8 deg); PSNR is "
                    "linear on [0, 25] dB; SSIM/Boundary F1/Composition F1 are linear on "
                    "[0, 1]."
                ),
                "anchors": {
                    "mis_median_deg": {"min": MIS_MIN_DEG, "max": MIS_MAX_DEG},
                    **{k: {"min": v[0], "max": v[1]} for k, v in FIXED_ANCHORS.items()},
                },
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def score_metric(
    values: list[float],
    higher_is_better: bool,
    lo: float,
    hi: float,
    log_scale: bool = False,
) -> np.ndarray:
    """Normalize to [0, 1] against fixed global anchors (lo, hi).

    ``lo``/``hi`` are constants for the metric (see FIXED_ANCHORS / MIS_MAX_DEG),
    not data-derived. Values are oriented so higher scores are always better and
    clipped to [0, 1]; non-finite entries score 0. With ``log_scale`` the mapping
    is linear in log-space between the (positive) anchors, which spreads a wide
    dynamic range of errors instead of bunching them near one end.
    """
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if log_scale:
        arr_c = np.clip(arr, lo, hi)
        pos = np.log(arr_c)
        lo_t, hi_t = np.log(lo), np.log(hi)
    else:
        pos = arr
        lo_t, hi_t = lo, hi
    span = hi_t - lo_t
    if higher_is_better:
        scores = (pos - lo_t) / span
    else:
        scores = (hi_t - pos) / span
    scores[~finite] = 0.0
    return np.clip(scores, 0.0, 1.0)


def task_rows(rows: list[dict[str, str]], dataset_task_prefix: str, scale: str) -> dict[str, dict[str, str]]:
    task = f"{dataset_task_prefix} {scale}"
    subset = {row["method"]: row for row in rows if row["task"] == task}
    missing = [method for method in METHODS if method not in subset]
    if missing:
        raise RuntimeError(f"Missing methods for {task}: {', '.join(missing)}")
    return subset


def render() -> None:
    setup_style()
    rows = read_rows()

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 12.7), sharey=True)
    group_centers = np.arange(len(METRICS), dtype=float) * 1.65
    group_width = 1.04
    bar_width = group_width / len(METHODS)
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2.0) * bar_width

    handles = []
    labels = []
    audit_rows: list[dict[str, object]] = []

    for row_idx, (_dataset_key, task_prefix, dataset_label, n_samples) in enumerate(DATASETS):
        for col_idx, scale in enumerate(SCALES):
            ax = axes[row_idx, col_idx]
            subset = task_rows(rows, task_prefix, scale)

            metric_scores: list[np.ndarray] = []
            for metric_key, _metric_label, higher_is_better in METRICS:
                if metric_key == "mis_median_deg":
                    lo, hi = MIS_MIN_DEG, MIS_MAX_DEG[task_prefix]
                else:
                    lo, hi = FIXED_ANCHORS[metric_key]
                metric_values = [float(subset[method][metric_key]) for method in METHODS]
                metric_scores.append(
                    score_metric(
                        metric_values,
                        higher_is_better,
                        lo,
                        hi,
                        log_scale=metric_key in LOG_METRICS,
                    )
                )

            score_matrix = np.stack(metric_scores, axis=1)
            for method_idx, method in enumerate(METHODS):
                edgecolor = "#111827" if method == "SG-SRAN" else "white"
                linewidth = 1.8 if method == "SG-SRAN" else 0.45
                bar = ax.bar(
                    group_centers + offsets[method_idx],
                    score_matrix[method_idx],
                    width=bar_width * 0.92,
                    color=COLORS[method],
                    edgecolor=edgecolor,
                    linewidth=linewidth,
                    label=method,
                )
                if row_idx == 0 and col_idx == 0:
                    handles.append(bar[0])
                    labels.append(method)
                for metric_idx, (metric_key, metric_label, higher_is_better) in enumerate(METRICS):
                    audit_rows.append(
                        {
                            "dataset": task_prefix,
                            "task": f"{task_prefix} {scale}",
                            "scale": scale,
                            "method": method,
                            "metric_key": metric_key,
                            "metric_label": metric_label.replace("\n", " "),
                            "higher_is_better": int(higher_is_better),
                            "raw_value": float(subset[method][metric_key]),
                            "normalized_bar_score": float(score_matrix[method_idx, metric_idx]),
                        }
                    )

            for boundary in (group_centers[:-1] + group_centers[1:]) / 2:
                ax.axvline(boundary, color="#d7dbe2", linewidth=0.8, zorder=0)

            ax.set_title(f"${scale[0]}\\times{scale[0]}$  (n={n_samples})", pad=9, weight="bold")
            ax.set_xticks(group_centers)
            ax.set_xticklabels([label for _key, label, _higher in METRICS])
            ax.set_ylim(0, 1.08)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.set_xlim(group_centers[0] - 0.88, group_centers[-1] + 0.88)
            ax.tick_params(axis="x", pad=8)
            ax.tick_params(axis="y", labelleft=True)
            ax.set_ylabel("Score")

        axes[row_idx, 0].text(
            -0.19,
            1.18,
            f"{'a' if row_idx == 0 else 'b'}  {dataset_label}",
            transform=axes[row_idx, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=18,
            weight="bold",
        )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=6,
        frameon=False,
        columnspacing=1.4,
        handlelength=1.5,
        handletextpad=0.45,
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.09, hspace=0.62, wspace=0.13)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "main_scaling.png", dpi=320)
    fig.savefig(FIG_DIR / "main_scaling.pdf")
    write_bar_audit(audit_rows)
    print(f"Wrote {FIG_DIR / 'main_scaling.png'}")
    print(f"Wrote {FIG_DIR / 'main_scaling.pdf'}")
    print(f"Wrote {BAR_AUDIT_CSV}")


if __name__ == "__main__":
    render()
