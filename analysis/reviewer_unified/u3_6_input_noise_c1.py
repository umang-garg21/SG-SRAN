#!/usr/bin/env python3
"""U3-6: ED Table 6 input-noise robustness, SG-SRAN IN718 row, C1 s42.

Wrapper around analysis/reviewer_input_noise_robustness.py: the fcc_in718 spec in
run_reviewer_phase3_decoder_diagnostics.MATERIALS (shared dict) is repointed to C1 s42
(exp_dir for the model, sample_dir for the clean LR/HR test arrays) and OUT is redirected.
Only the SG-SRAN method is run (same corruptions, seeds and metrics). Baseline rows are
unchanged: analysis/out/reviewer_input_noise_robustness/fcc_in718.json.

Time saver (default; --no-reuse to disable): the cluster-threshold sweep scorer
(reviewer_cluster_threshold_sweep.py score_exp, queued for C1 s42) uses the identical
corrupt() function, seeds, test arrays and metrics for clean / scatter 1,2 deg /
misindex 5,10 %. If its C1 s42 JSON exists and names the same run, those five rows are
reused and only scatter 0.5 deg and misindex 2 % are computed (~33 min each instead of
~3.8 h for all seven).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

PUBLISHED = rc.ROOT / "analysis/out/reviewer_input_noise_robustness/fcc_in718.json"
SWEEP = [rc.ROOT / "analysis/out/reviewer_cluster_threshold_sweep" / n for n in
         ("IN718_cluster5deg_ti64conv_s42.json", "IN718_cluster5deg_ti64conv.json")]


def main() -> None:
    rc.require(rc.c1_run(42) / "checkpoints/best_model.pt", rc.c1_test_dir(42) / "summary.json",
               finished_runs=(rc.c1_run(42),))
    import analysis.run_reviewer_phase3_decoder_diagnostics as ph3
    spec = next(m for m in ph3.MATERIALS if m["key"] == "fcc_in718")
    spec["exp_dir"] = rc.c1_run(42)
    spec["sample_dir"] = rc.c1_sr_dir(42)
    import reviewer_input_noise_robustness as rn
    out = rc.step_dir("u3_6_ed_table6_input_noise")
    rn.OUT = out
    reused = []
    if "--no-reuse" not in sys.argv:
        run_rel = str(rc.c1_run(42).relative_to(rc.ROOT))
        for p in SWEEP:
            if p.exists():
                rows = json.loads(p.read_text())
                if all(r["run"] == run_rel and r["n"] == 147 for r in rows) and len(rows) == 5:
                    reused = [dict(r, method="SG-SRAN", source=str(p)) for r in rows]
                    break
    have = {(r["corruption"], float(r["level"])) for r in reused}
    rn.CONDITIONS = [c for c in rn.CONDITIONS if (c[0], float(c[1])) not in have]
    print("reused rows:", sorted(have), "computing:", rn.CONDITIONS, flush=True)
    sys.argv = [sys.argv[0], "fcc_in718", "SG-SRAN"]
    rn.main()
    computed = json.loads((out / "fcc_in718_SG-SRAN.json").read_text())
    order = {(k, float(l)): i for i, (k, l) in enumerate(
        [("clean", 0.0), ("scatter", 0.5), ("scatter", 1.0), ("scatter", 2.0), ("misindex", 0.02), ("misindex", 0.05), ("misindex", 0.10)])}
    new = sorted(computed + reused, key=lambda r: order[(r["corruption"], float(r["level"]))])
    rc.write_json(out / "fcc_in718_SG-SRAN_C1_all_conditions.json", new)
    pub = json.loads(PUBLISHED.read_text()) if PUBLISHED.exists() else []
    merged = [dict(r, method="SG-SRAN (C1 unified)") for r in new] + \
             [dict(r, method="SG-SRAN (submitted, reference)") if r["method"] == "SG-SRAN" else r for r in pub]
    rc.write_json(out / "fcc_in718_merged_with_published_baselines.json", merged)


if __name__ == "__main__":
    main()
