#!/usr/bin/env python3
"""U4-3: ED Fig. 4 scaling (2x2 / 4x4 / 8x8), IN718 SG-SRAN rows from the C1 runs.

Starts from the current published scaling table
(Paper/Submit_version_all/evals/current_scaling_20260717.csv; the renderers' default
Paper/Latest_EBSD_SR_Nature_NMI path is stale) and recomputes ONLY the three IN718 SG-SRAN
rows, with the same functions as analysis/render_current_isotropic_scaling_panel.py
(evaluate_material_scale_method + compute_extra_metrics_for_row: mean/median/p90, BF1,
IPF PSNR/SSIM, composition F1). Every other row (classical, learned baselines, Ti-6Al-4V)
is kept verbatim. Then:
  * render_current_isotropic_scaling_panel.plot(rows)  -> step/figs/main_scaling.{pdf,png}
  * render_current_scaling_grouped_bars.render() with CSV_PATH / audit paths / FIG_DIR
    redirected -> step/grouped_bars/main_scaling.{pdf,png} (the ED Fig. 4 layout).
Inputs: C1 x2 / C1 s42 (4x4) / C1 x8 test_best summaries.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

PUB_CSV = rc.CURRENT_PAPER / "evals/current_scaling_20260717.csv"
C1_SUMMARIES = {
    "2x2": rc.UNIFIED / "scaling_x2_s42/inference/test_best/summary.json",
    "4x4": rc.c1_test_dir(42) / "summary.json",
    "8x8": rc.UNIFIED / "scaling_x8_s42/inference/test_best/summary.json",
}


def main() -> None:
    rc.require(PUB_CSV, *C1_SUMMARIES.values())
    out = rc.step_dir("u4_3_ed_fig4_scaling")
    import render_current_isotropic_scaling_panel as sp
    sp.PAPER_DIR, sp.FIG_DIR, sp.EVAL_DIR = out, out / "figs", out / "evals"
    sp.ANALYSIS_OUT_DIR = out / "analysis_copy"
    with open(PUB_CSV, newline="") as f:
        rows = sp.canonicalize_method_keys(list(csv.DictReader(f)))
    # The published CSV carries some display labels (e.g. "Atindama"); map them back to method keys.
    label2key = {v["label"]: k for k, v in sp.METHOD_STYLES.items()}
    for r in rows:
        if r["method"] not in sp.METHOD_ORDER:
            r["method"] = label2key.get(r["method"], r["method"])
    old = [r for r in rows if r["material"] == "IN718" and r["method"] == "OCRP"]
    assert len(old) == 3, len(old)
    rows = [r for r in rows if not (r["material"] == "IN718" and r["method"] == "OCRP")]
    spec = dict(sp.SUMMARY_PATHS["IN718"])
    new = []
    for scale, summary in C1_SUMMARIES.items():
        row = sp.evaluate_material_scale_method("IN718", spec, scale, "OCRP", summary, "full_scale")
        row.update(sp.compute_extra_metrics_for_row(row))
        row["model"] = "SG-SRAN unified C1 (5x5, 5 deg, Ti64 conv)"
        new.append(row)
        print(f"IN718 {scale} C1: mean={row['mis_mean_deg']:.3f} median={row['mis_median_deg']:.3f} "
              f"BF1={row['boundary_f1']:.3f} CompF1={row['composition_f1']:.3f}", flush=True)
    rows = sp.normalize_row_labels(rows + new)
    rows.sort(key=lambda r: (str(r["material"]), str(r["scale"]), sp.METHOD_ORDER.index(str(r["method"]))))
    out_rows = sp.rows_with_display_method_names(rows)
    (out / "evals").mkdir(exist_ok=True)
    csv_path = out / "evals/current_scaling_C1.csv"
    sp.write_csv(csv_path, out_rows)
    rc.write_json(out / "evals/current_scaling_C1.json", {
        "provenance": {"source_csv": str(PUB_CSV), "recomputed": "IN718 SG-SRAN 2x2/4x4/8x8 from unified C1 runs",
                       "summaries": {k: str(v) for k, v in C1_SUMMARIES.items()},
                       "replaced_published_rows": old},
        "rows": out_rows})
    sp.plot(rows)

    import render_current_scaling_grouped_bars as gb
    gb.PAPER_DIR = out
    gb.CSV_PATH = csv_path
    gb.BAR_AUDIT_CSV = out / "evals/current_scaling_barplot_values_C1.csv"
    gb.BAR_AUDIT_JSON = out / "evals/current_scaling_barplot_values_C1.json"
    gb.FIG_DIR = out / "grouped_bars"
    gb.render()


if __name__ == "__main__":
    main()
