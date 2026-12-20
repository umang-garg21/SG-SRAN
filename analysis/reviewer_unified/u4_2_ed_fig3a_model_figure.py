#!/usr/bin/env python3
"""U4-2: ED Fig. 3a (Open718 LR / SG-SRAN / HR IPF triptych) from C1 s42.

Wrapper around analysis/render_current_nmi_model_figures.py: QSR_PAPER_DIR -> step dir,
OPEN718_FCC_SPEC exp_dir -> C1 s42 (best_model.pt), hr_source -> the Open718 HR array of
the current paper folder (Paper/Submit_version_all/Open_718_Test_hr_x_block_0.npy; the
script's default Paper/Latest_EBSD_SR_Nature_NMI no longer exists), cached triplet NOT
reused (forces a fresh C1 forward pass; the triplet is written to the step dir). The
Ti-6Al-4V triptych (SAVED_TRIPTYCHS) is re-rendered from unchanged files.

Scale bars: the renderer draws them itself (draw_boxed_scale_bar); the legacy
analysis/add_extended_figure_scale_bars.py patches fixed PNG paths in folders that no longer
exist and is NOT needed / not run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

HR_SOURCE = rc.CURRENT_PAPER / "Open_718_Test_hr_x_block_0.npy"


def main() -> None:
    rc.require(rc.c1_run(42) / "checkpoints/best_model.pt", HR_SOURCE, finished_runs=(rc.c1_run(42),))
    out = rc.step_dir("u4_2_ed_fig3a")
    os.environ["QSR_PAPER_DIR"] = str(out)
    import render_current_nmi_model_figures as mf
    assert os.path.realpath(mf.FIG_DIR).startswith(os.path.realpath(out)), mf.FIG_DIR
    mf.OPEN718_FCC_SPEC.update({
        "name": "open718_unified_C1_seed42",
        "exp_dir": rc.c1_run(42),
        "hr_source": HR_SOURCE,
        "checkpoint": "best_model.pt",
        "reuse_cached_triplet": False,
    })
    raise SystemExit(mf.main())


if __name__ == "__main__":
    main()
