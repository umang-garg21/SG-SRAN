#!/usr/bin/env python3
"""U4-1: Fig. 4a / trained-baseline IPF-Z grid, SG-SRAN column from C1 s42.

  patch  : re-executes analysis/patch_sample_comparison_all_methods_4x4.ipynb cells 1-17 the
           same way analysis/run_patch_sample_comparison_all_methods_4x4_direct_reynolds.py does,
           with the OCRP experiment -> C1 s42 best_model.pt, outputs -> step dir, and
           METHODS_TO_RUN = ["OCRP"] (SG-SRAN only; env U41_METHODS="OCRP,Nearest,..." to add more).
           The notebook still loads every baseline checkpoint (cheap) but runs none of them.
  render : analysis/render_latest_nmi_extended_fig3_trained_baselines.py with
           IN718_DIRS["sg_sran"] -> C1 s42 test predictions, OPEN718_IPFZ_DIR -> a merged folder
           (published baseline/HR IPF-Z PNGs copied unchanged + the new ocrp_ipf_z.png), and
           QSR_PAPER_DIR -> step dir. The Ti-6Al-4V grid is re-rendered from unchanged files.
           OPEN718_TRIPLET_DIR (LR/HR of the Open718 block; data, not model) is unchanged.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

STEP = "u4_1_fig4a_sgsran_column"
SAMPLE = "Open_718_Test_hr_x_block_0"
PUB_IPFZ = rc.ROOT / "analysis/out/patch_sample_comparison_all_methods_4x4_direct_reynolds" / SAMPLE / "boundary/ipfz"


def cmd_patch() -> None:
    rc.require(rc.c1_run(42) / "checkpoints/best_model.pt", finished_runs=(rc.c1_run(42),))
    import run_patch_sample_comparison_all_methods_4x4_direct_reynolds as runner
    out_root = rc.step_dir(STEP) / "patch_sample_comparison"
    c1_expr = f'Path({str(rc.c1_run(42))!r})'
    new_out = f'FIG_ROOT = Path({str(out_root)!r}) / sample_id'
    methods = [m for m in os.environ.get("U41_METHODS", "OCRP").split(",") if m]

    def patch(src: str) -> str:
        src = runner.patch_cell_source(src)          # published substitutions (-> published s42, best_model.pt)
        src = src.replace(runner.NEW_EXP, c1_expr)   # then published s42 -> C1 s42
        src = src.replace(runner.NEW_OUT, new_out)
        # Open718 HR block moved out of Paper/EBSD_SR_Nature_v3; identical copy (md5 94dd6c4c...) lives here.
        src = src.replace("Paper/EBSD_SR_Nature_v3/Open_718_Test_hr_x_block_0", "Paper/Submit_version_all/Open_718_Test_hr_x_block_0")
        src = src.replace("METHODS_TO_RUN = list(METHODS.keys())", f"METHODS_TO_RUN = {methods!r}")
        return src

    os.chdir(rc.ROOT)
    nb = json.loads(runner.NB_PATH.read_text())
    srcs = {i: patch("".join(nb["cells"][i].get("source", []))) for i in range(1, 18)}
    assert any(c1_expr in s for s in srcs.values()), "C1 experiment substitution did not apply"
    assert any(new_out in s for s in srcs.values()), "output-dir substitution did not apply"
    assert any("METHODS_TO_RUN = [" in s for s in srcs.values()), "METHODS_TO_RUN substitution did not apply"
    assert not any("ocrp_direct_reynolds_isometric_l4_s42" in s for s in srcs.values()), "published run path survived"
    ns = {"__name__": "__main__"}
    for i, src in srcs.items():
        print(f"\n===== EXEC notebook cell {i} =====", flush=True)
        t0 = time.time()
        try:
            exec(compile(src, f"{runner.NB_PATH}:cell{i}:unified_C1", "exec"), ns)
        except Exception:
            traceback.print_exc()
            raise
        print(f"===== DONE cell {i} in {time.time() - t0:.1f}s =====", flush=True)
    print("FIG_ROOT", ns.get("FIG_ROOT"), "\nOCRP checkpoint", ns.get("checkpoint_new_anchorless_ocrp"))
    assert Path(str(ns.get("checkpoint_new_anchorless_ocrp"))).resolve() == (rc.c1_run(42) / "checkpoints/best_model.pt").resolve()


def cmd_render() -> None:
    new_png = rc.OUT_ROOT / STEP / "patch_sample_comparison" / SAMPLE / "boundary/ipfz/ocrp_ipf_z.png"
    rc.require(new_png, PUB_IPFZ, rc.c1_sr_dir(42))
    out = rc.step_dir(STEP)
    merged = out / "merged_open718_ipfz"
    merged.mkdir(exist_ok=True)
    for p in PUB_IPFZ.glob("*.png"):
        if p.name != "ocrp_ipf_z.png":
            shutil.copy2(p, merged / p.name)
    shutil.copy2(new_png, merged / "ocrp_ipf_z.png")
    os.environ["QSR_PAPER_DIR"] = str(out / "render")
    import render_latest_nmi_extended_fig3_trained_baselines as r3
    assert os.path.realpath(r3.FIG_DIR).startswith(os.path.realpath(out))
    r3.OPEN718_IPFZ_DIR = merged
    r3.IN718_DIRS["sg_sran"] = rc.c1_sr_dir(42)
    r3.main()


if __name__ == "__main__":
    {"patch": cmd_patch, "render": cmd_render}[sys.argv[1]]()
