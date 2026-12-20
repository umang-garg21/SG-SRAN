#!/usr/bin/env python3
"""U3-1: five-seed aggregate of the C1 per-seed evaluate_single_sgsran_summary JSONs.

Inputs : analysis/out/reviewer_in718_w5c5_full_panel/sgsran_w5_cluster5deg_ti64conv_s{42..46}.json
         (written by the separate infer+eval job; same evaluator and protocol as the published rows)
Outputs: <out>/per_seed.csv, aggregate.json, aggregate.md (mean, sample SD (ddof=1), plus the s42 row)
Also prints the published (w9c2) and C2 (w5c5) five-seed means from the same folder for reference.
Modelled on analysis/reviewer_in718_w5c5_full_panel_aggregate.py.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

M = [("mis_mean_deg", "Mean (deg)"), ("mis_median_deg", "Median (deg)"), ("p68_deg", "p68 (deg)"),
     ("p95_deg", "p95 (deg)"), ("p99_deg", "p99 (deg)"), ("boundary_f1", "Boundary F1"),
     ("boundary_precision", "Boundary precision"), ("boundary_recall", "Boundary recall"),
     ("composition_f1", "Composition F1"), ("composition_precision", "Composition precision"),
     ("composition_recall", "Composition recall"), ("spurious_rate", "Spurious rate"),
     ("interior_mean_deg", "Interior mean (deg)"), ("boundary_band_mean_deg", "Boundary-band mean (deg)"),
     ("psnr_ipf_xyz_db", "PSNR IPF (dB)"), ("ssim_ipf_xyz", "SSIM IPF")]
CONFIGS = {"C1": "sgsran_w5_cluster5deg_ti64conv_s{s}.json", "published_w9c2": "w9c2_s{s}.json", "C2_w5c5": "w5c5_s{s}.json"}


def load(cfg: str) -> list[dict]:
    rows = []
    for s in rc.SEEDS:
        p = rc.FULL_PANEL / CONFIGS[cfg].format(s=s)
        if p.exists():
            d = json.loads(p.read_text())["summary"]
            rows.append({"config": cfg, "seed": s, **{k: d.get(k) for k, _ in M}, "source": str(p)})
    return rows


def main() -> None:
    rc.require(*[rc.FULL_PANEL / CONFIGS["C1"].format(s=s) for s in rc.SEEDS])
    out = rc.step_dir("u3_1_table1b_table2")
    rows = {c: load(c) for c in CONFIGS}
    allrows = [r for c in CONFIGS for r in rows[c]]
    with open(out / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        w.writeheader()
        w.writerows(allrows)
    agg = {}
    for c, rs in rows.items():
        if len(rs) < 2:
            continue
        agg[c] = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs]}
        for k, _ in M:
            v = [r[k] for r in rs if r[k] is not None]
            agg[c][k] = {"mean": st.mean(v), "sd": st.stdev(v), "s42": next((r[k] for r in rs if r["seed"] == 42), None)}
    rc.write_json(out / "aggregate.json", agg)
    lines = ["| metric | C1 five-seed mean ± SD | C1 s42 | published 9x9/2deg mean ± SD | C2 5x5/5deg mean ± SD |",
             "|---|---|---|---|---|"]
    for k, name in M:
        def cell(c):
            a = agg.get(c, {}).get(k)
            return f"{a['mean']:.4f} ± {a['sd']:.4f}" if a else "n/a"
        lines.append(f"| {name} | {cell('C1')} | {agg['C1'][k]['s42']:.4f} | {cell('published_w9c2')} | {cell('C2_w5c5')} |")
    lines.append("")
    lines.append("SD = sample SD (ddof=1) over seeds 42-46. Composition F1 is the 8-neighbour boundary-window "
                 "composition F1 (5 deg) from evaluate_single_sgsran_summary.py. C2 s42 weights were later "
                 "overwritten; its s42 row is from the original weights.")
    (out / "aggregate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
