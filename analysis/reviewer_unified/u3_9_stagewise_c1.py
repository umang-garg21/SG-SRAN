#!/usr/bin/env python3
"""U3-9 / U4-5: stagewise decoded error (Results "98.0% ... at most 0.02 deg") and ED Fig. 6.

  numbers : analysis/render_current_stagewise_progression.py (the generator of
            Paper/.../EBSD_SR_Nature_v4/evals/current_direct_reynolds_stagewise_20260707.json;
            see analysis/out/current_stagewise_direct_reynolds_20260707.log) run on C1 s42
            best_model.pt over all 147 Test patches. PAPER_DIR/FIG_DIR/EVAL_DIR are redirected
            into the step dir. Writes current_direct_reynolds_stagewise_C1_s42.json and
            stagewise_numbers.json (routed-step share of the encode->final drop, and the change
            from the routed patch to the final output).
  figure  : analysis/render_fig8_stagewise_interpretability.py with panel a = the new IN718 JSON +
            the unchanged Ti-6Al-4V JSON (Paper/Submit_version_all/evals), panel b = decoded stage
            walkthrough of Test sample 0 from an all-epochs C1 checkpoint (see --panel-b-ckpt).
            Its panel cache and provenance are written to the step dir (QSR_PAPER_DIR /
            QSR_STAGEWISE_SOURCE_EVAL_DIR point there), never to the paper folders.

C1 has a single HR refinement conv (use_hr_conv2 = false). The stage list is left as in the
published code: "HR refine 2" then equals "HR refine 1" exactly (pass-through), which is
also how the published Ti-6Al-4V JSON (same conv block) looks, so the two materials share
the same x axis in ED Fig. 6a. stagewise_numbers.json reports the identity check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

STEP = "u3_9_u4_5_stagewise"
TAG = "current_direct_reynolds_stagewise_C1_s42"
TI64_JSON = rc.CURRENT_PAPER / "evals/current_direct_reynolds_stagewise_ti64_dic_20260717.json"


def cmd_numbers(gpu: str | None) -> None:
    rc.require(rc.c1_run(42) / "checkpoints/best_model.pt", finished_runs=(rc.c1_run(42),))
    out = rc.step_dir(STEP)
    import render_current_stagewise_progression as rs
    rs.PAPER_DIR = out
    rs.FIG_DIR = out / "figs"
    rs.EVAL_DIR = out / "evals"
    sys.argv = [sys.argv[0], "--exp-dir", str(rc.c1_run(42)), "--checkpoint", "best_model.pt",
                "--split", "Test", "--out-stem", "stagewise_progression_C1_s42", "--out-tag", TAG]
    if gpu is not None:
        sys.argv += ["--gpu-id", gpu]
    rs.main()
    summarize()


def summarize() -> None:
    out = rc.OUT_ROOT / STEP
    d = json.loads((out / "evals" / f"{TAG}.json").read_text())
    m = {r["stage"]: r["mean_deg"] for r in d["summary"]}
    final = m.get("hr_refine_2", m.get("hr_refine_1"))
    total = m["encode_lr"] - final
    routed = m["context_refine"] - m["routed_patch"]
    res = {
        "stage_means_deg": m,
        "routed_step_share_of_total_drop_pct": 100.0 * routed / total,
        "final_minus_routed_deg": final - m["routed_patch"],
        "max_abs_change_after_routing_deg": max(abs(m[k] - m["routed_patch"]) for k in m if k.startswith("hr_refine")),
        "hr_refine_2_equals_hr_refine_1": m.get("hr_refine_2") == m.get("hr_refine_1"),
        "published_IN718": {"routed_share_pct": 98.0, "hr_refinement_change_at_most_deg": 0.02},
        "n_samples": d["summary"][0]["n_samples"],
        "checkpoint": d["provenance"]["checkpoint_path"],
    }
    rc.write_json(out / "stagewise_numbers.json", res)


def allepochs_best_ckpt() -> Path:
    """Epoch file of the all-epochs run whose stored epoch field equals best_model.pt's."""
    import torch
    ck = rc.UNIFIED / "allepochs_s42/checkpoints"
    best = torch.load(ck / "best_model.pt", map_location="cpu", weights_only=False)["epoch"]
    cand = ck / f"epoch_{best + 1:04d}.pt"
    assert torch.load(cand, map_location="cpu", weights_only=False)["epoch"] == best, cand
    return cand


def cmd_figure(panel_b_ckpt: str) -> None:
    allep = rc.UNIFIED / "allepochs_s42"
    out = rc.step_dir(STEP)
    rc.require(out / "evals" / f"{TAG}.json", TI64_JSON, allep / "checkpoints/best_model.pt", finished_runs=(allep,))
    os.environ["QSR_PAPER_DIR"] = str(out / "fig8")
    os.environ["QSR_STAGEWISE_SOURCE_EVAL_DIR"] = str(out / "fig8/evals")
    (out / "fig8/evals").mkdir(parents=True, exist_ok=True)
    (out / "fig8/figs").mkdir(parents=True, exist_ok=True)
    import render_fig8_stagewise_interpretability as f8
    assert os.path.realpath(f8.PANEL_CACHE).startswith(os.path.realpath(out)), f8.PANEL_CACHE
    f8.IN718_EXP = rc.NoResolvePath(allep)
    f8.STAGEWISE_INPUTS[0]["path"] = out / "evals" / f"{TAG}.json"
    f8.STAGEWISE_INPUTS[0]["title"] = "IN718 (FCC)"
    f8.STAGEWISE_INPUTS[1]["path"] = TI64_JSON
    if panel_b_ckpt == "allepochs_best":
        ckpt = allepochs_best_ckpt()
    elif panel_b_ckpt == "canonical":
        ckpt = rc.c1_run(42) / "checkpoints/best_model.pt"
        f8.IN718_EXP = rc.NoResolvePath(rc.c1_run(42))
    else:
        ckpt = allep / "checkpoints" / panel_b_ckpt
    rc.require(ckpt)
    orig = f8._resolve_checkpoint

    def resolve(cfg, exp_dir, name):  # the script hard-codes "epoch_0012.pt"
        return ckpt
    f8._resolve_checkpoint = resolve
    print(f"panel b checkpoint: {ckpt} (published used allepochs epoch_0012.pt)", flush=True)
    f8.main()
    f8._resolve_checkpoint = orig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["numbers", "summarize", "figure"])
    ap.add_argument("--gpu-id", default=None)
    ap.add_argument("--panel-b-ckpt", default="allepochs_best",
                    help="allepochs_best (default) | canonical (C1 s42 best_model.pt) | epoch_XXXX.pt of allepochs_s42")
    a = ap.parse_args()
    if a.what == "numbers":
        cmd_numbers(a.gpu_id)
    elif a.what == "summarize":
        summarize()
    else:
        cmd_figure(a.panel_b_ckpt)


if __name__ == "__main__":
    main()
