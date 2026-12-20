#!/usr/bin/env python3
"""U3-3: ED Table 2 boundary P/R/F1 at 2/3/5/10 deg, five seeds, for IN718 SG-SRAN C1 (CPU).

Wrapper around analysis/reviewer_boundary_pr_five_seed.py: RUNS is replaced by a single
IN718 entry whose SG-SRAN pattern points at the C1 seed runs and whose HR reference is
the C1 s42 test inference (identical test patches; the job asserts each run's own HR
matches the reference). OUT is redirected. All other rows (Ti-6Al-4V, every baseline)
are unchanged and copied from the published per_seed.json, then everything is
re-aggregated into one five_seed_summary.csv.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

import reviewer_boundary_pr_five_seed as bpr  # noqa: E402

PUBLISHED = rc.ROOT / "analysis/out/reviewer_boundary_pr_five_seed/per_seed.json"


def main() -> None:
    rc.require(*[rc.c1_test_dir(s) / "summary.json" for s in rc.SEEDS], PUBLISHED)
    out = rc.step_dir("u3_3_ed_table2_boundary_pr")
    ref = str(rc.c1_sr_dir(42).relative_to(rc.ROOT))
    pattern = str(rc.c1_run(42).relative_to(rc.ROOT)).replace("_s42", "_s{s}")
    bpr.RUNS = {"IN718": ("Oh", ref, {"SG-SRAN": pattern})}
    bpr.OUT = out
    jobs = [("IN718", "SG-SRAN", s, pattern.format(s=s)) for s in rc.SEEDS]
    with Pool(len(jobs)) as pool:
        res = pool.map(bpr.job, jobs)
    new_rows = [{"material": m, "method": meth, "seed": s, "threshold_deg": t, **v, "source": "C1 unified (recomputed)"}
                for m, meth, s, r in res for t, v in r.items()]
    pub = json.loads(PUBLISHED.read_text())
    kept = [dict(r, source="published (unchanged)") for r in pub if not (r["material"] == "IN718" and r["method"] == "SG-SRAN")]
    old_sg = [dict(r, method="SG-SRAN (submitted 9x9/2deg)", source="published IN718 SG-SRAN, reference only")
              for r in pub if r["material"] == "IN718" and r["method"] == "SG-SRAN"]
    rows = new_rows + kept + old_sg
    rc.write_json(out / "per_seed.json", rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    agg = df.groupby(["material", "method", "threshold_deg"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    agg.to_csv(out / "five_seed_summary.csv")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
