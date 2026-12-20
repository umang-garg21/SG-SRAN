#!/usr/bin/env python3
"""U4-7: ED Fig. 7a (IN718 -> CoNi zero-shot IPF-Z, all methods) with the C1 SG-SRAN.

Wrapper around analysis/render_latest_nmi_zero_shot_all_methods_ipfz.py: the CoNi spec's
reference_dir (LR/HR source) and SG-SRAN dir -> experiments/Zero_shot_performance_CoNi_x250/
unified_C1_s42/inference/train_best/sr_quaternions; QSR_PAPER_DIR -> step dir. Baseline
predictions are the unchanged cached ones; panel b (Ti-6Al-4V -> Ti-Al) is re-rendered
from unchanged files. Same samples (5, 12).
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

NEW = rc.CONI_NEW / "inference/train_best/sr_quaternions"


def main() -> None:
    rc.require(NEW, NEW.parent / "summary.json")
    out = rc.step_dir("u4_7_ed_fig7a_coni")
    os.environ["QSR_PAPER_DIR"] = str(out)
    import render_latest_nmi_zero_shot_all_methods_ipfz as zf
    assert os.path.realpath(zf.FIG_DIR).startswith(os.path.realpath(out)) and os.path.realpath(zf.OUT_DIR).startswith(os.path.realpath(out))
    orig = zf._specs

    def specs():
        res = []
        for s in orig():
            if s.caption_name == "CoNi":
                dirs = dict(s.method_dirs)
                assert "ocrp_direct_reynolds_isometric_l4_s42" in str(dirs["SG-SRAN"])
                dirs["SG-SRAN"] = NEW
                s = dataclasses.replace(s, reference_dir=NEW, method_dirs=dirs)
            res.append(s)
        return res
    zf._specs = specs
    raise SystemExit(zf.main())


if __name__ == "__main__":
    main()
