#!/usr/bin/env python3
"""U3-2 / U3-4: boundary-window composition (ED Table 1, ED Table 4) for the C1 SG-SRAN only.

Thin wrapper around analysis/evaluate_boundary_spurious_composition.py. It repoints the
SG-SRAN ("OCRP") reference/prediction directory of one dataset in
metric_panel_hardened.DATASETS (mutated in place, so the evaluator sees it) and runs only
the OCRP method; baselines and classical rows are unchanged and are taken from the
published CSV (copied next to the new rows as *_published_baselines.csv for convenience).

  python analysis/reviewer_unified/composition_wrapper.py --dataset IN718_indist --gpus 0
  python analysis/reviewer_unified/composition_wrapper.py --dataset CoNi_zeroshot --gpus 0
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

import metric_panel_hardened as mph  # noqa: E402
import evaluate_boundary_spurious_composition as ebsc  # noqa: E402

NEW_REF = {
    "IN718_indist": (rc.c1_sr_dir(42), "u3_2_ed_table1_composition",
                     rc.ROOT / "Paper/202607_Umang_EBSD_SR_paper__NMI/EBSD_SR_Nature_v4/evals/boundary_composition_prf_8nbr_5deg_20260708.csv"),
    "CoNi_zeroshot": (rc.CONI_NEW / "inference/train_best/sr_quaternions", "u3_4_coni_zeroshot",
                      rc.CURRENT_PAPER / "evals/boundary_composition_prf_8nbr_5deg_coni_zeroshot.csv"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(NEW_REF))
    ap.add_argument("--gpus", default="0")
    args = ap.parse_args()
    ref, step, pub_csv = NEW_REF[args.dataset]
    rc.require(ref)
    old = mph.DATASETS[args.dataset]["ref"]
    mph.DATASETS[args.dataset]["ref"] = str(ref)
    assert ebsc.DATASETS[args.dataset]["ref"] == str(ref)  # same dict object
    out = rc.step_dir(step) / "composition"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.dataset}: OCRP ref {old} -> {ref}", flush=True)
    sys.argv = [sys.argv[0], "--datasets", args.dataset, "--methods", "OCRP", "--gpus", args.gpus,
                "--out-dir", str(out), "--out-prefix", f"composition_{args.dataset}_C1_s42"]
    rc_ = ebsc.main()
    if pub_csv.exists():  # published baseline rows for side-by-side tables (not recomputed)
        with open(pub_csv) as f:
            rows = [r for r in csv.DictReader(f) if r.get("dataset") == args.dataset and r.get("method") != "OCRP"]
        if rows:
            with open(out / f"composition_{args.dataset}_published_baselines.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    raise SystemExit(rc_)


if __name__ == "__main__":
    main()
