#!/usr/bin/env python3
"""Boundary precision/recall/F1 and threshold sensitivity table (reviewers R1-03c, R1-03e).

Inputs are the independently recomputed Phase-2 sweeps over the seed-42 (single-run)
prediction sets. Ti-6Al-4V rows store pooled precision/recall directly. IN718 rows store
pooled F1 and pooled HR/SR boundary-pixel fractions over identically sized patches; with
TP+FN = g*N and TP+FP = s*N, F1 = 2TP/((g+s)N) gives precision = F1(g+s)/(2s) and
recall = F1(g+s)/(2g) exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "analysis/out/reviewer_phase2_threshold_sweeps_recomputed"
OUT = ROOT / "analysis/out/reviewer_boundary_precision_recall"
ORDER = ["Nearest", "Bicubic", "SLERP", "Symm-SLERP", "Atindama", "Q-RBSA", "QEDSR", "EDSR",
         "RCAN", "SAN", "HAN", "SG-SRAN"]


def canon(name: str) -> str:
    n = name.lower()
    for key, val in [("atindama", "Atindama"), ("qrbsa", "Q-RBSA"), ("q-rbsa", "Q-RBSA"),
                     ("qedsr", "QEDSR"), ("edsr", "EDSR"), ("rcan", "RCAN"), ("san", "SAN"),
                     ("han", "HAN"), ("ocrp", "SG-SRAN"), ("sg-sran", "SG-SRAN"),
                     ("symm", "Symm-SLERP"), ("sym", "Symm-SLERP"), ("slerp", "SLERP"),
                     ("bicubic", "Bicubic"), ("nearest", "Nearest")]:
        if key in n:
            return val
    return name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(SWEEP / "in718/boundary_sensitivity_sweep.csv")
    a = a[a.band_radius_px == 5].copy()
    g, s = a.gt_boundary_fraction, a.sr_boundary_fraction
    a["precision"] = a.boundary_f1 * (g + s) / (2 * s)
    a["recall"] = a.boundary_f1 * (g + s) / (2 * g)
    a["material"] = "IN718"
    b = pd.read_csv(SWEEP / "ti64_dic_mclean/boundary_threshold_sweep.csv")
    b = b.rename(columns={"boundary_precision": "precision", "boundary_recall": "recall"})
    b["material"] = "Ti-6Al-4V"
    cols = ["material", "method", "threshold_deg", "precision", "recall", "boundary_f1"]
    d = pd.concat([a[cols], b[cols]], ignore_index=True)
    d["method"] = d.method.map(canon)
    d.to_csv(OUT / "boundary_precision_recall_all_thresholds.csv", index=False)
    print(sorted(d.method.unique()))

    lines = []
    for mat in ["IN718", "Ti-6Al-4V"]:
        lines.append(rf"\midrule\multicolumn{{7}}{{l}}{{\textit{{{mat} $4\times4$}}}}\\\midrule")
        m = d[d.material == mat]
        for meth in ORDER:
            r = m[m.method == meth]
            if r.empty:
                continue
            at = {t: r[r.threshold_deg == t] for t in (2.0, 5.0, 10.0)}
            p5 = at[5.0].iloc[0]
            f = [f"{at[t].iloc[0].boundary_f1:.3f}" if len(at[t]) else "--" for t in (2.0, 5.0, 10.0)]
            label = r"\textbf{SG-SRAN (ours)}" if meth == "SG-SRAN" else meth
            lines.append(f"{label} & {p5.precision:.3f} & {p5.recall:.3f} & {f[1]} & {f[0]} & {f[2]} \\\\")
    (OUT / "table_rows.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
