#!/usr/bin/env python3
"""U3-4: IN718->CoNi zero-shot metrics (Table 3a/3b) for the unified C1 model.

  zeroshot : analysis/evaluate_zeroshot_learned_baselines.py with OCRP_SUMMARY -> new CoNi
             inference and every output path redirected into the step dir. That script
             evaluates classical + learned baselines + SG-SRAN in one pass; the baselines'
             predictions are the unchanged cached ones (learned_baselines_4x4/*), only the
             metric computation is repeated (20 patches, ~minutes). Its import dir
             Paper/EBSD_SR_Nature_v4/evals no longer exists, so the helper modules are taken
             from Paper/EBSD_SR_Nature_old/evals (identical helpers used by the other scripts).
  p68      : analysis/evaluate_p68_table_metrics.py restricted to the CoNi task with the new
             CoNi SG-SRAN summary; SG-SRAN parameter count patched to the C1 value (27.076K).
             --with-in718 also adds the IN718 task with the C1 five-seed SG-SRAN rows (baselines
             in that task are then recomputed from their cached predictions too).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

sys.path.insert(0, str(rc.ROOT / "Paper/EBSD_SR_Nature_old/evals"))

CONI_SUMMARY = rc.CONI_NEW / "inference/train_best/summary.json"
C1_PARAMS_K = 27.076  # from param_counts.py (C1 s42 best_model.pt, trainable)


def run_zeroshot(out: Path) -> None:
    import evaluate_zeroshot_learned_baselines as ez
    ez.OCRP_SUMMARY = CONI_SUMMARY
    ez.OUT_ANALYSIS_JSON = out / "zeroshot_coni_4x4_all_baselines_metrics.json"
    ez.OUT_ANALYSIS_CSV = out / "zeroshot_coni_4x4_all_baselines_metrics.csv"
    ez.OUT_ANALYSIS_SAMPLE_CSV = out / "zeroshot_coni_4x4_all_baselines_persample.csv"
    ez.OUT_PAPER_JSON = out / "paper_copy_zeroshot_coni_4x4_all_baselines_metrics.json"
    ez.OUT_PAPER_CSV = out / "paper_copy_zeroshot_coni_4x4_all_baselines_summary.csv"
    ez.OUT_PAPER_SAMPLE_CSV = out / "paper_copy_zeroshot_coni_4x4_all_baselines_persample.csv"
    ez.main()


def run_p68(out: Path, with_in718: bool, device: str) -> None:
    import evaluate_p68_table_metrics as p68
    orig_specs = p68.dataset_specs

    def specs():
        keep = []
        for spec in orig_specs():
            if spec["task"] == "IN718 -> CoNi 4x4":
                spec["common"] = CONI_SUMMARY
                spec["learned_single"] = [(m, (CONI_SUMMARY if m == "SG-SRAN" else p)) for m, p in spec["learned_single"]]
                keep.append(spec)
            elif spec["task"] == "IN718 4x4" and with_in718:
                spec["common"] = rc.c1_test_dir(42) / "summary.json"
                spec["learned"] = [(m, s, (rc.c1_test_dir(s) / "summary.json" if m == "SG-SRAN" else p))
                                   for m, s, p in spec["learned"]]
                keep.append(spec)
        return keep

    orig_params = p68.params_k_for

    def params_k_for(method: str, task: str):
        if method == "SG-SRAN" and ("IN718" in task):
            return C1_PARAMS_K
        return orig_params(method, task)

    p68.dataset_specs = specs
    p68.params_k_for = params_k_for
    sys.argv = [sys.argv[0], "--device", device, "--out-dir", str(out)]
    p68.main()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["zeroshot", "p68"])
    ap.add_argument("--with-in718", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    need = [CONI_SUMMARY]
    if args.with_in718:
        need += [rc.c1_test_dir(s) / "summary.json" for s in rc.SEEDS]
    rc.require(*need)
    base = rc.step_dir("u3_4_coni_zeroshot")
    if args.what == "zeroshot":
        out = base / "zeroshot_metrics"
        out.mkdir(exist_ok=True)
        run_zeroshot(out)
    else:
        out = base / ("p68_with_in718" if args.with_in718 else "p68")
        out.mkdir(exist_ok=True)
        run_p68(out, args.with_in718, args.device)


if __name__ == "__main__":
    main()
