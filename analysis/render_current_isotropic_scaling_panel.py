#!/usr/bin/env python3
"""Render the corrected Reynolds SG-SRAN scale-dependence panel.

The panel is intentionally strict: every listed method must have seed-42
summaries for 2x2, 4x4, and 8x8 on both IN718 and the matched Ti64 DIC HCP
benchmark before the figure is written.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LEGACY_EVAL_DIR = ROOT / "Paper/EBSD_SR_Nature_old/evals"
ANALYSIS_DIR = ROOT / "analysis"
for path in (ROOT, LEGACY_EVAL_DIR, ANALYSIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_anchorless_test_metrics as ev  # noqa: E402
import torch  # noqa: E402
from evaluate_boundary_spurious_composition import count_spurious_for_sample  # noqa: E402
from metric_panel_hardened import (  # noqa: E402
    configure_symmetry as configure_hardened_symmetry,
    conjugated_ops,
    ipf_eval,
    ipf_xyz_metrics,
    load_quat,
)
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


PAPER_DIR = ROOT / "Paper/Latest_EBSD_SR_Nature_NMI"
FIG_DIR = PAPER_DIR / "figs"
EVAL_DIR = PAPER_DIR / "evals"
ANALYSIS_OUT_DIR = ROOT / "analysis/out/ti64_dic_mclean_matched_scaling_seed42"

SUMMARY_PATHS = {
    "IN718": {
        "label": "IN718 (FCC)",
        "symmetry": "O",
        "scales": {
            "2x2": ROOT
            / "experiments/direct_reynolds_isometric_scaling/IN718/"
            / "ocrp_direct_reynolds_isometric_l4_x2_s42/inference/test_best/summary.json",
            "4x4": ROOT
            / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
            / "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/summary.json",
            "8x8": ROOT
            / "experiments/direct_reynolds_isometric_scaling/IN718/"
            / "ocrp_direct_reynolds_isometric_l4_x8_s42/inference/test_best/summary.json",
        },
    },
    "Ti64_DIC_Mclean_full_Train": {
        "label": "Ti64 DIC (HCP)",
        "symmetry": "D6",
        "scales": {
            "2x2": ROOT
            / "experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/"
            / "ocrp_w5local_x2_s42/inference/test_best/summary.json",
            "4x4": ROOT
            / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
            / "ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best/summary.json",
            "8x8": ROOT
            / "experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/"
            / "ocrp_w5local_x8_s42/inference/test_best/summary.json",
        },
    },
}

LEARNED_METHOD_SLUGS = {
    "Atindama inpainting": "atindama",
    "Q-RBSA-adapted": "qrbsa",
    "QEDSR": "qedsr",
    "EDSR": "edsr",
    "RCAN": "rcan",
    "SAN": "san",
    "HAN": "han",
}


def learned_summary_path(material: str, method: str, scale: str) -> Path:
    slug = LEARNED_METHOD_SLUGS[method]
    if material == "Ti64_DIC_Mclean_full_Train":
        if scale == "4x4":
            return (
                ROOT
                / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs"
                / f"{slug}_s42/inference/test_best/summary.json"
            )
        scale_num = scale[0]
        return (
            ROOT
            / "experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train"
            / f"{slug}_x{scale_num}_s42/inference/test_best/summary.json"
        )
    if scale == "4x4":
        return ROOT / f"experiments/{material}/seed_runs/{slug}_4x4_s42/inference/test/summary.json"
    scale_num = scale[0]
    return (
        ROOT
        / "experiments/direct_reynolds_isometric_scaling"
        / material
        / f"{slug}_x{scale_num}_s42/inference/test_best/summary.json"
    )

FULL_SCALE_METHODS = ["Nearest", "Bicubic", "SLERP", "Symm-SLERP", "OCRP"]
LEARNED_METHODS = ["Atindama inpainting", "Q-RBSA-adapted", "QEDSR", "EDSR", "RCAN", "SAN", "HAN"]
METHOD_ORDER = FULL_SCALE_METHODS[:-1] + LEARNED_METHODS + ["OCRP"]
METHOD_STYLES = {
    "OCRP": {"label": "SG-SRAN", "color": "#111827", "lw": 2.8, "marker": "o", "ms": 6.0, "zorder": 20, "ls": "-"},
    "Nearest": {"label": "Nearest", "color": "#7a8797", "lw": 1.35, "marker": "s", "ms": 4.4, "zorder": 3, "ls": "--"},
    "Bicubic": {"label": "Bicubic", "color": "#c98230", "lw": 1.35, "marker": "^", "ms": 4.4, "zorder": 3, "ls": "--"},
    "SLERP": {"label": "SLERP", "color": "#5f9f75", "lw": 1.35, "marker": "D", "ms": 4.4, "zorder": 3, "ls": "--"},
    "Symm-SLERP": {"label": "Symm-SLERP", "color": "#b65f5f", "lw": 1.35, "marker": "P", "ms": 4.6, "zorder": 3, "ls": "--"},
    "Atindama inpainting": {"label": "Atindama", "color": "#8b5cf6", "lw": 1.05, "marker": "X", "ms": 5.2, "zorder": 12, "ls": ":"},
    "Q-RBSA-adapted": {"label": "Q-RBSA", "color": "#0891b2", "lw": 1.05, "marker": "v", "ms": 5.2, "zorder": 12, "ls": ":"},
    "QEDSR": {"label": "QEDSR", "color": "#2563eb", "lw": 1.05, "marker": "<", "ms": 5.2, "zorder": 12, "ls": ":"},
    "EDSR": {"label": "EDSR", "color": "#d97706", "lw": 1.05, "marker": ">", "ms": 5.2, "zorder": 12, "ls": ":"},
    "RCAN": {"label": "RCAN", "color": "#db2777", "lw": 1.05, "marker": "h", "ms": 5.2, "zorder": 12, "ls": ":"},
    "SAN": {"label": "SAN", "color": "#16a34a", "lw": 1.05, "marker": "*", "ms": 6.5, "zorder": 12, "ls": ":"},
    "HAN": {"label": "HAN", "color": "#9333ea", "lw": 1.05, "marker": "p", "ms": 5.2, "zorder": 12, "ls": ":"},
}
CLASSICAL_METHOD_SET = {"Nearest", "Bicubic", "SLERP", "Symm-SLERP"}
EXTRA_METRIC_FIELDS = ("psnr_ipf_xyz_db", "ssim_ipf_xyz", "composition_f1")

NMI_FONT = ["Nimbus Sans", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": NMI_FONT,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#d7dbe2",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.7,
            "axes.facecolor": "#fcfcfd",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize_row_labels(rows: list[dict]) -> list[dict]:
    material_task = {
        "IN718": "IN718",
        "Ti64_DIC_Mclean_full_Train": "Ti64 DIC",
    }
    for row in rows:
        material = str(row.get("material", ""))
        scale = str(row.get("scale", ""))
        if material in material_task and scale:
            row["task"] = f"{material_task[material]} {scale}"
    return rows


def canonicalize_method_keys(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        fixed = dict(row)
        if str(fixed.get("method", "")) == "SG-SRAN":
            fixed["method"] = "OCRP"
        out.append(fixed)
    return out


def rows_with_display_method_names(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        fixed = dict(row)
        method = str(fixed.get("method", ""))
        if method in METHOD_STYLES:
            fixed["method"] = str(METHOD_STYLES[method]["label"])
        out.append(fixed)
    return out


def bind_symmetry(symmetry: str) -> None:
    ev.SYM = resolve_symmetry(symmetry)
    ev.SYM_QUATS = proper_symmetry_quaternions(ev.SYM)
    ev._SLERP_SYM_OPS_4X4 = ev.make_symmetry_4x4(symmetry, device="cpu", dtype=ev.torch.float32)


def provider_for(method: str):
    if method == "OCRP":
        return ev.provider_from_saved_sr
    if method == "Nearest":
        return ev.provider_from_upsampler(ev.upsample_nn)
    if method == "Bicubic":
        return ev.provider_from_upsampler(ev.upsample_bicubic)
    if method == "SLERP":
        return ev.provider_from_upsampler(ev.upsample_slerp)
    if method == "Symm-SLERP":
        return ev.provider_from_upsampler(ev.upsample_symm_slerp)
    if method in LEARNED_METHODS:
        return ev.provider_from_saved_sr
    raise KeyError(method)


def field_for_record(method: str, rec: dict, lr: np.ndarray, hr: np.ndarray) -> np.ndarray:
    if method == "Nearest":
        return ev.upsample_nn(lr, tuple(hr.shape[:2]))
    if method == "Bicubic":
        return ev.upsample_bicubic(lr, tuple(hr.shape[:2]))
    if method == "SLERP":
        return ev.upsample_slerp(lr, tuple(hr.shape[:2]))
    if method == "Symm-SLERP":
        return ev.upsample_symm_slerp(lr, tuple(hr.shape[:2]))
    return load_quat(Path(rec["sr_npy"]))


def row_has_extra_metrics(row: dict) -> bool:
    for field in EXTRA_METRIC_FIELDS:
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            return False
        if not np.isfinite(value):
            return False
    return True


def compute_extra_metrics_for_row(row: dict) -> dict:
    material = str(row["material"])
    scale = str(row["scale"])
    method = str(row["method"])
    summary_path = ROOT / str(row["summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    symmetry = str(SUMMARY_PATHS[material]["symmetry"])
    sym_quats = configure_hardened_symmetry(symmetry)
    ops_np = conjugated_ops(sym_quats).astype(np.float32)
    device = os.environ.get("QSR_SCALING_COMPOSITION_DEVICE")
    if not device:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    threshold_deg = float(os.environ.get("QSR_SCALING_COMPOSITION_THRESHOLD_DEG", "5.0"))
    chunk_centers = int(os.environ.get("QSR_SCALING_COMPOSITION_CHUNK_CENTERS", "8192"))

    psnr_values = []
    ssim_values = []
    totals = {
        "gt_boundary_centers": 0,
        "boundary_window_observations": 0,
        "spurious_observations": 0,
        "gt_orientation_groups": 0,
        "recovered_gt_orientation_groups": 0,
    }
    n_valid = 0

    for rec in summary["records"]:
        lr = load_quat(Path(rec["lr_npy"]))
        hr = load_quat(Path(rec["hr_npy"]))
        sr = field_for_record(method, rec, lr, hr)
        if sr.shape != hr.shape:
            raise ValueError(f"{material} {scale} {method}: {sr.shape} != {hr.shape}")
        # ipf_xyz_metrics expects pre-rendered HR maps; compute them once here
        # through the same helper module to keep PSNR/SSIM identical to tables.
        psnr_ipf, ssim_ipf = ipf_xyz_metrics(sr, ipf_eval.render_three_ipf(hr))
        psnr_values.append(psnr_ipf)
        ssim_values.append(ssim_ipf)
        comp = count_spurious_for_sample(
            hr,
            sr,
            ops_np,
            device=device,
            threshold_deg=threshold_deg,
            chunk_centers=chunk_centers,
        )
        for key in totals:
            totals[key] += int(comp[key])
        n_valid += 1

    observed = int(totals["boundary_window_observations"])
    spurious_rate = float(totals["spurious_observations"] / observed) if observed else float("nan")
    composition_precision = float(1.0 - spurious_rate) if observed else float("nan")
    group_denom = int(totals["gt_orientation_groups"])
    composition_recall = (
        float(totals["recovered_gt_orientation_groups"] / group_denom)
        if group_denom
        else float("nan")
    )
    composition_f1 = (
        float(
            2.0
            * composition_precision
            * composition_recall
            / (composition_precision + composition_recall)
        )
        if np.isfinite(composition_precision)
        and np.isfinite(composition_recall)
        and composition_precision + composition_recall
        else float("nan")
    )
    return {
        "material": material,
        "scale": scale,
        "method": method,
        "psnr_ipf_xyz_db": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "ssim_ipf_xyz": float(np.mean(ssim_values)) if ssim_values else float("nan"),
        "composition_f1": composition_f1,
        "composition_precision": composition_precision,
        "composition_recall": composition_recall,
        "spurious_rate": spurious_rate,
        "composition_n_valid_samples": n_valid,
        **totals,
    }


def augment_rows_with_extra_metrics(rows: list[dict]) -> list[dict]:
    pending = [row for row in rows if not row_has_extra_metrics(row)]
    if not pending:
        return rows
    max_workers = min(len(pending), int(os.environ.get("QSR_SCALING_EXTRA_WORKERS", "1")))
    print(f"Computing PSNR/SSIM/composition metrics for {len(pending)} scaling rows", flush=True)
    extras: dict[tuple[str, str, str], dict] = {}
    if max_workers <= 1:
        for row in pending:
            extra = compute_extra_metrics_for_row(row)
            key = (extra["material"], extra["scale"], extra["method"])
            extras[key] = extra
            print(f"extra metrics done {key}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(compute_extra_metrics_for_row, row) for row in pending]
            for future in as_completed(futures):
                extra = future.result()
                key = (extra["material"], extra["scale"], extra["method"])
                extras[key] = extra
                print(f"extra metrics done {key}", flush=True)
    out = []
    for row in rows:
        merged = dict(row)
        key = (str(row["material"]), str(row["scale"]), str(row["method"]))
        if key in extras:
            merged.update(extras[key])
        out.append(merged)
    return out


def evaluate_all() -> list[dict]:
    missing = []
    for spec in SUMMARY_PATHS.values():
        for path in spec["scales"].values():
            if not path.exists():
                missing.append(str(path.relative_to(ROOT)))
    for material in SUMMARY_PATHS:
        for scale in ("2x2", "4x4", "8x8"):
            for method in LEARNED_METHODS:
                path = learned_summary_path(material, method, scale)
                if not path.exists():
                    missing.append(str(path.relative_to(ROOT)))
    if missing:
        raise FileNotFoundError("Missing scaling/learned-baseline summaries:\n" + "\n".join(missing))

    jobs = []
    for material, spec in SUMMARY_PATHS.items():
        for scale, summary_path in spec["scales"].items():
            for method in FULL_SCALE_METHODS:
                jobs.append((material, dict(spec), scale, method, summary_path, "full_scale"))
            for method in LEARNED_METHODS:
                jobs.append((material, dict(spec), scale, method, learned_summary_path(material, method, scale), "scale_specific"))
    max_workers = min(len(jobs), int(os.environ.get("QSR_SCALING_WORKERS", "6")))
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(evaluate_material_scale_method, *job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: (str(row["material"]), str(row["scale"]), METHOD_ORDER.index(str(row["method"]))))
    expected_rows = len(SUMMARY_PATHS) * 3 * len(METHOD_ORDER)
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} scaling rows, got {len(rows)}")
    return rows


def evaluate_material_scale_method(
    material: str,
    spec: dict,
    scale: str,
    method: str,
    summary_path: Path,
    protocol: str,
) -> dict:
    bind_symmetry(str(spec["symmetry"]))
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    summary["task"] = f"{material} {scale}"
    print(f"Evaluating {material} {scale} {method}", flush=True)
    row, _ = ev.evaluate_method(summary, method, provider_for(method), compute_scalars=False)
    row["material"] = material
    row["scale"] = scale
    row["summary"] = str(Path(summary_path).relative_to(ROOT))
    row["protocol"] = protocol
    return row


def plot(rows: list[dict]) -> None:
    setup_style()
    data = {
        (row["material"], row["scale"], row["method"]): row
        for row in rows
    }
    x_labels = ["2x2", "4x4", "8x8"]
    x = np.arange(len(x_labels))
    metrics = [
        ("mis_mean_deg", r"Mean $d_{\mathrm{Stab}}$ ($^\circ$)"),
        ("psnr_ipf_xyz_db", "PSNR (dB)"),
        ("ssim_ipf_xyz", "SSIM"),
        ("boundary_f1", "Boundary F1"),
        ("composition_f1", "Composition F1"),
    ]
    materials = [("IN718", "IN718 (FCC)"), ("Ti64_DIC_Mclean_full_Train", "Ti64 DIC (HCP)")]

    fig, axes = plt.subplots(len(metrics), 2, figsize=(8.8, 9.2), sharex="col")
    for col, (material, title) in enumerate(materials):
        axes[0, col].set_title(title)
        for row_idx, (metric, ylabel) in enumerate(metrics):
            ax = axes[row_idx, col]
            for method in METHOD_ORDER:
                vals = [
                    float(data[(material, scale, method)][metric])
                    if (material, scale, method) in data
                    else np.nan
                    for scale in x_labels
                ]
                if not np.isfinite(vals).any():
                    continue
                style = METHOD_STYLES[method]
                ax.plot(
                    x,
                    vals,
                    color=style["color"],
                    lw=style["lw"],
                    ls=style["ls"],
                    marker=style["marker"],
                    ms=style["ms"],
                    label=style["label"] if row_idx == 0 and col == 0 else None,
                    zorder=style["zorder"],
                    markeredgecolor="white" if method in LEARNED_METHODS else style["color"],
                    markeredgewidth=0.45 if method in LEARNED_METHODS else 0.0,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel("Upsampling factor" if row_idx == len(metrics) - 1 else "")
            ax.set_ylabel(ylabel if col == 0 else "")
            ax.margins(x=0.08)
            if metric in {"boundary_f1", "composition_f1", "ssim_ipf_xyz"}:
                ax.set_ylim(0.0, 1.02)
            else:
                ax.set_ylim(bottom=0.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.03))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(FIG_DIR / "main_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "main_scaling.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    csv_path = EVAL_DIR / "current_scaling_20260717.csv"
    json_path = EVAL_DIR / "current_scaling_20260717.json"
    fallback_json_path = ANALYSIS_OUT_DIR / "ti64_dic_matched_scaling_seed42.json"
    payload = None
    if os.environ.get("QSR_SCALING_PLOT_ONLY") == "1":
        if json_path.exists():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            rows = list(payload["rows"])
            if not all(row_has_extra_metrics(row) for row in rows) and csv_path.exists():
                rows = read_csv(csv_path)
        elif fallback_json_path.exists():
            payload = json.loads(fallback_json_path.read_text(encoding="utf-8"))
            rows = list(payload["rows"])
            if not all(row_has_extra_metrics(row) for row in rows) and (
                ANALYSIS_OUT_DIR / "ti64_dic_matched_scaling_seed42.csv"
            ).exists():
                rows = read_csv(ANALYSIS_OUT_DIR / "ti64_dic_matched_scaling_seed42.csv")
        else:
            rows = read_csv(csv_path)
    else:
        rows = evaluate_all()
    rows = canonicalize_method_keys(rows)
    rows = normalize_row_labels(augment_rows_with_extra_metrics(rows))
    output_rows = rows_with_display_method_names(rows)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, output_rows)
    write_csv(ANALYSIS_OUT_DIR / "ti64_dic_matched_scaling_seed42.csv", output_rows)
    if payload is None:
        payload = {
            "provenance": {
                "note": "Corrected seed-42 scale-dependence panel using IN718 and matched Ti64 DIC summaries for 2x2, 4x4, and 8x8.",
                "learned_baseline_note": "All learned baselines use scale-specific seed-42 predictions; SG-SRAN uses Reynolds-isometric routing.",
                "plotted_metrics": [
                    "mean misorientation",
                    "IPF-X/Y/Z PSNR",
                    "IPF-X/Y/Z SSIM",
                    "Boundary F1",
                    "boundary-window Composition F1",
                ],
                "methods": [str(METHOD_STYLES[method]["label"]) for method in METHOD_ORDER],
            },
            "rows": output_rows,
        }
    else:
        payload.setdefault("provenance", {})["note"] = (
            "Corrected seed-42 scale-dependence panel using IN718 and matched Ti64 DIC "
            "summaries for 2x2, 4x4, and 8x8."
        )
        payload.setdefault("provenance", {})["learned_baseline_note"] = (
            "All learned baselines use scale-specific seed-42 predictions; "
            "SG-SRAN uses the corrected Reynolds-isometric router."
        )
        payload["provenance"]["plotted_metrics"] = [
            "mean misorientation",
            "IPF-X/Y/Z PSNR",
            "IPF-X/Y/Z SSIM",
            "Boundary F1",
            "boundary-window Composition F1",
        ]
        payload["provenance"]["methods"] = [
            str(METHOD_STYLES[method]["label"]) for method in METHOD_ORDER
        ]
        payload["rows"] = output_rows
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (ANALYSIS_OUT_DIR / "ti64_dic_matched_scaling_seed42.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    plot(rows)
    print(f"wrote {FIG_DIR / 'main_scaling.pdf'}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
