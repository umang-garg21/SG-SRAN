#!/usr/bin/env python3
"""Evaluate Ti64-full-train checkpoints zero-shot on Ti_Al_1pct 4x4."""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "Paper/EBSD_SR_Nature_v4/evals"
for path in (ROOT, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_anchorless_test_metrics as anchor_eval  # noqa: E402
import export_test_psnr_ssim_ipf as ipf_eval  # noqa: E402
from analysis.evaluate_zeroshot_learned_baselines import (  # noqa: E402
    _evaluate_summary,
    _load_summary,
    _write_csv,
)
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


OUT_ROOT = ROOT / "experiments/Zero_shot_performance_TiAl_from_Ti64_DIC_Mclean_full_train"
TASK = "Ti64 full-train -> Ti_Al_1pct 4x4"
COMMON_SUMMARY = (
    OUT_ROOT
    / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json"
)

LEARNED_SUMMARIES = OrderedDict(
    [
        (
            "Atindama inpainting",
            OUT_ROOT
            / "atindama_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "EDSR",
            OUT_ROOT / "edsr_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "QEDSR",
            OUT_ROOT / "qedsr_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "Q-RBSA-adapted",
            OUT_ROOT
            / "qrbsa_adapted_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "RCAN",
            OUT_ROOT / "rcan_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "SAN",
            OUT_ROOT / "san_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "HAN",
            OUT_ROOT / "han_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "Phase-kernel PS",
            OUT_ROOT
            / "phase_kernel_ps_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "OCRP",
            OUT_ROOT / "ocrp_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
        (
            "OCRP w5-local",
            OUT_ROOT
            / "ocrp_w5local_ti64fulltrain_to_tial_4x4/inference/test_best/summary.json",
        ),
    ]
)


def _configure_hcp_symmetry(device: torch.device) -> torch.Tensor:
    symmetry = resolve_symmetry("D6h")
    anchor_eval.SYM = symmetry
    ipf_eval.SYM = symmetry
    anchor_eval.SYM_QUATS = proper_symmetry_quaternions(symmetry)
    anchor_eval._SLERP_SYM_OPS_4X4 = anchor_eval.make_symmetry_4x4(
        "D6h", device="cpu", dtype=torch.float32
    )
    symmetry_ops = torch.as_tensor(
        proper_symmetry_quaternions(symmetry),
        dtype=torch.float64,
        device=device,
    ).clone()
    symmetry_ops[:, 1:] *= -1.0
    return symmetry_ops


def evaluate(device: torch.device) -> tuple[list[dict], list[dict]]:
    symmetry_ops = _configure_hcp_symmetry(device)
    common = _load_summary(COMMON_SUMMARY, task=TASK)

    providers = OrderedDict(
        [
            ("Nearest", lambda _rec, lr, hr: anchor_eval.upsample_nn(lr, hr.shape[:2])),
            ("Bicubic", lambda _rec, lr, hr: anchor_eval.upsample_bicubic(lr, hr.shape[:2])),
            ("SLERP", lambda _rec, lr, hr: anchor_eval.upsample_slerp(lr, hr.shape[:2])),
            (
                "Symm-SLERP",
                lambda _rec, lr, hr: anchor_eval.upsample_symm_slerp(lr, hr.shape[:2]),
            ),
        ]
    )

    rows: list[dict] = []
    samples: list[dict] = []
    for method, provider in providers.items():
        print(f"Evaluating {method}", flush=True)
        row, sample_rows = _evaluate_summary(
            common, method, device, symmetry_ops, sr_provider=provider
        )
        rows.append(row)
        samples.extend(sample_rows)

    for method, path in LEARNED_SUMMARIES.items():
        print(f"Evaluating {method}", flush=True)
        summary = _load_summary(path, task=TASK)
        row, sample_rows = _evaluate_summary(summary, method, device, symmetry_ops)
        rows.append(row)
        samples.extend(sample_rows)

    return rows, samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Force CPU evaluation.")
    args = parser.parse_args()

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    rows, samples = evaluate(device)

    payload = {
        "protocol": {
            "target": "Ti_Al_1pct_QSR_x4, HCP D6h, zero-shot Test split",
            "source": "Ti64_DIC_Mclean full-train 4x4 best checkpoints without Ti_Al retraining",
            "num_samples": int(rows[0]["num_samples"]) if rows else 0,
            "invalid_target_pixels": "Pixels with HR quaternion norm <= 1e-8 are excluded from scalar metrics and boundary counts.",
            "orientation_metric": "Minimum misorientation over the 12 proper hexagonal rotations.",
            "boundary_metric": "5 degree four-neighbour boundary mask; F1 pooled over valid target pixels.",
        },
        "rows": rows,
    }

    analysis_dir = OUT_ROOT / "analysis"
    analysis_json = analysis_dir / "all_methods_ti64fulltrain_to_tial_4x4_metrics.json"
    analysis_csv = analysis_dir / "all_methods_ti64fulltrain_to_tial_4x4_metrics.csv"
    analysis_sample_csv = analysis_dir / "all_methods_ti64fulltrain_to_tial_4x4_persample.csv"
    out_json = ROOT / "analysis/out/zeroshot_tial_from_ti64fulltrain_4x4_metrics.json"
    out_csv = ROOT / "analysis/out/zeroshot_tial_from_ti64fulltrain_4x4_metrics.csv"
    out_sample_csv = ROOT / "analysis/out/zeroshot_tial_from_ti64fulltrain_4x4_persample.csv"

    for path in (analysis_json, out_json):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")
    _write_csv(analysis_csv, rows)
    _write_csv(analysis_sample_csv, samples)
    _write_csv(out_csv, rows)
    _write_csv(out_sample_csv, samples)

    print(f"Wrote {analysis_csv}")
    print(f"Wrote {out_csv}")
    for row in sorted(rows, key=lambda item: item["mis_mean_deg"]):
        print(
            f"{row['method']:>20s}  mean={row['mis_mean_deg']:.3f}  "
            f"median={row['mis_median_deg']:.3f}  p90={row['mis_p90_deg']:.3f}  "
            f"F1={row['boundary_f1']:.3f}  SSIM={row['ssim_ipf_xyz']:.3f}"
        )


if __name__ == "__main__":
    main()
