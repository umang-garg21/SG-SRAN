#!/usr/bin/env python3
"""U3-10: ED sensitivity table, IN718 SG-SRAN window x clustering threshold x conv block (CPU).

Pure aggregation of existing JSONs (no inference). Rows (IN718, Test, 147 patches):
  9x9 / 2 deg / IN718 conv  (submitted)   full panel: reviewer_in718_w5c5_full_panel/w9c2_s{42..46}.json
                                          robustness: reviewer_input_noise_robustness/fcc_in718.json (SG-SRAN, s42)
  5x5 / 2 deg / IN718 conv                full panel: in718_ocrp_w5window_ablation_20260717_2256/metrics_w5window.json (s42)
                                          robustness: reviewer_cluster_threshold_sweep/IN718_cluster2deg.json (s42)
  5x5 / 3 deg / IN718 conv                robustness (incl. clean): reviewer_cluster_threshold_sweep/IN718_cluster3deg.json (s42)
  5x5 / 5 deg / IN718 conv  (C2)          full panel: w5c5_s{42..46}.json; robustness: IN718_cluster5deg{,_s43..46}.json
  5x5 / 5 deg / Ti64 conv   (C1, unified) full panel: sgsran_w5_cluster5deg_ti64conv_s{42..46}.json
                                          robustness: IN718_cluster5deg_ti64conv{,_s42,_s43..46}.json
plus the Ti-6Al-4V threshold sweep (5x5, Ti64 conv, s42): Ti64_cluster{2,3,5}deg.json.
Seed counts are reported per cell. Missing inputs (C1 still running) are reported as
"pending"; re-run the step when they exist.
Footnote: C2 s42 numbers come from weights that were later overwritten (s42_rerun exists).
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

SW = rc.ROOT / "analysis/out/reviewer_cluster_threshold_sweep"
W5 = rc.ROOT / "analysis/out/in718_ocrp_w5window_ablation_20260717_2256/metrics_w5window.json"
NOISE = rc.ROOT / "analysis/out/reviewer_input_noise_robustness/fcc_in718.json"
NOISE_TI = rc.ROOT / "analysis/out/reviewer_input_noise_robustness/hcp_ti6al4v.json"
PANEL_METRICS = [("mis_mean_deg", "mean"), ("p95_deg", "p95"), ("boundary_f1", "BF1"), ("composition_f1", "CompF1")]
ROB = [("clean", 0.0), ("scatter", 1.0), ("scatter", 2.0), ("misindex", 0.05), ("misindex", 0.1)]

CONFIGS = [
    {"material": "IN718", "label": "9x9 / 2 deg / IN718 conv (submitted)", "window": 9, "thr": 2, "conv": "IN718 (lr k5; 2 HR k7, 0.3)",
     "panel": [rc.FULL_PANEL / f"w9c2_s{s}.json" for s in rc.SEEDS], "rob": [("noise", NOISE)]},
    {"material": "IN718", "label": "5x5 / 2 deg / IN718 conv", "window": 5, "thr": 2, "conv": "IN718",
     "panel": [W5], "rob": [("sweep", SW / "IN718_cluster2deg.json")]},
    {"material": "IN718", "label": "5x5 / 3 deg / IN718 conv", "window": 5, "thr": 3, "conv": "IN718",
     "panel": [], "rob": [("sweep", SW / "IN718_cluster3deg.json")]},
    {"material": "IN718", "label": "5x5 / 5 deg / IN718 conv (C2)", "window": 5, "thr": 5, "conv": "IN718",
     "panel": [rc.FULL_PANEL / f"w5c5_s{s}.json" for s in rc.SEEDS],
     "rob": [("sweep", SW / "IN718_cluster5deg.json")] + [("sweep", SW / f"IN718_cluster5deg_s{s}.json") for s in (43, 44, 45, 46)],
     "note": "C2 s42 weights later overwritten; s42 values are from the original weights"},
    {"material": "IN718", "label": "5x5 / 5 deg / Ti64 conv (C1, unified)", "window": 5, "thr": 5, "conv": "Ti-6Al-4V (lr k3; 1 HR k3, 0.2)",
     "panel": [rc.FULL_PANEL / f"sgsran_w5_cluster5deg_ti64conv_s{s}.json" for s in rc.SEEDS],
     "rob": [("sweep_any", [SW / "IN718_cluster5deg_ti64conv.json", SW / "IN718_cluster5deg_ti64conv_s42.json"])]
            + [("sweep", SW / f"IN718_cluster5deg_ti64conv_s{s}.json") for s in (43, 44, 45, 46)]},
    {"material": "Ti-6Al-4V", "label": "5x5 / 2 deg / Ti64 conv", "window": 5, "thr": 2, "conv": "Ti-6Al-4V",
     "panel": [], "rob": [("sweep", SW / "Ti64_cluster2deg.json")]},
    {"material": "Ti-6Al-4V", "label": "5x5 / 3 deg / Ti64 conv", "window": 5, "thr": 3, "conv": "Ti-6Al-4V",
     "panel": [], "rob": [("sweep", SW / "Ti64_cluster3deg.json")]},
    {"material": "Ti-6Al-4V", "label": "5x5 / 5 deg / Ti64 conv (submitted)", "window": 5, "thr": 5, "conv": "Ti-6Al-4V",
     "panel": [], "rob": [("sweep", SW / "Ti64_cluster5deg.json")]},
]


def ms(v: list[float]) -> tuple[float | None, float | None, int]:
    if not v:
        return None, None, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else None), len(v)


def rob_rows(kind, src) -> list[dict] | None:
    if kind == "sweep_any":
        src = next((p for p in src if p.exists()), None)
        if src is None:
            return None
        kind = "sweep"
    if not Path(src).exists():
        return None
    rows = json.loads(Path(src).read_text())
    if kind == "noise":
        rows = [r for r in rows if r["method"] == "SG-SRAN"]
    return rows


def main() -> None:
    out = rc.step_dir("u3_10_sensitivity_table")
    table, pending = [], []
    for c in CONFIGS:
        row = {"material": c["material"], "config": c["label"], "window": c["window"], "threshold_deg": c["thr"], "conv_block": c["conv"]}
        panels = [json.loads(p.read_text())["summary"] for p in c["panel"] if p.exists()]
        pending += [str(p) for p in c["panel"] if not p.exists()]
        for k, name in PANEL_METRICS:
            m, s, n = ms([p[k] for p in panels if p.get(k) is not None])
            row[f"{name}_mean"], row[f"{name}_sd"], row[f"{name}_n"] = m, s, n
        robs = []
        for kind, src in c["rob"]:
            r = rob_rows(kind, src)
            if r is None:
                pending.append(str(src))
            else:
                robs.append(r)
        for kind, level in ROB:
            vals = [x["mean_err_deg"] for r in robs for x in r if x["corruption"] == kind and abs(float(x["level"]) - level) < 1e-9]
            bf = [x["boundary_f1"] for r in robs for x in r if x["corruption"] == kind and abs(float(x["level"]) - level) < 1e-9]
            tag = f"{kind}{level:g}"
            row[f"rob_{tag}_mean"], row[f"rob_{tag}_sd"], row[f"rob_{tag}_n"] = ms(vals)
            row[f"rob_{tag}_bf1_mean"] = ms(bf)[0]
        row["note"] = c.get("note", "")
        table.append(row)
    with open(out / "sensitivity_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    rc.write_json(out / "sensitivity_table.json", {"rows": table, "pending_inputs": pending})

    def fmt(m, s, n, d=2):
        if m is None:
            return "--"
        core = f"{m:.{d}f}" + (f" $\\pm$ {s:.{d}f}" if s is not None else "")
        return core + f"$^{{({n})}}$"
    lines = [r"% Auto-generated by analysis/reviewer_unified/u3_10_sensitivity_table.py -- draft, not in the manuscript",
             r"\begin{tabular}{llllllllll}", r"\toprule",
             r"Material & Window & $\tau_c$ & Conv block & Mean ($^\circ$) & BF1 & Comp.\ F1 & Scatter 1$^\circ$ & Scatter 2$^\circ$ & Mis-index 10\% \\",
             r"\midrule"]
    for r in table:
        lines.append(" & ".join([
            r["material"], f"{r['window']}$\\times${r['window']}", f"{r['threshold_deg']}$^\\circ$",
            r["conv_block"].split(" (")[0] + (" (C1)" if "C1" in r["config"] else " (C2)" if "C2" in r["config"] else " (submitted)" if "submitted" in r["config"] else ""),
            fmt(r["mean_mean"], r["mean_sd"], r["mean_n"]) if r["mean_n"] else fmt(r["rob_clean0_mean"], r["rob_clean0_sd"], r["rob_clean0_n"]),
            fmt(r["BF1_mean"], r["BF1_sd"], r["BF1_n"], 3) if r["BF1_n"] else (f"{r['rob_clean0_bf1_mean']:.3f}" if r["rob_clean0_bf1_mean"] is not None else "--"),
            fmt(r["CompF1_mean"], r["CompF1_sd"], r["CompF1_n"], 3),
            fmt(r["rob_scatter1_mean"], r["rob_scatter1_sd"], r["rob_scatter1_n"]),
            fmt(r["rob_scatter2_mean"], r["rob_scatter2_sd"], r["rob_scatter2_n"]),
            fmt(r["rob_misindex0.1_mean"], r["rob_misindex0.1_sd"], r["rob_misindex0.1_n"]),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% Superscript (n) = number of seeds. Mean/BF1/Comp.F1 from the full metric panel where available,",
              r"% otherwise clean-condition values of the robustness scorer (same test set; Comp.F1 then --).",
              r"% Robustness columns: mean misorientation (deg) under LR corruption, reviewer_input_noise_robustness protocol.",
              r"% C2 s42 values come from weights that were later overwritten (sgsran_w5_cluster5deg_s42_rerun exists).",
              r"% Ti-6Al-4V rows: seed 42 only."]
    (out / "sensitivity_table.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if pending:
        print("\nPENDING inputs (re-run this step when they exist):\n  " + "\n  ".join(pending))


if __name__ == "__main__":
    main()
