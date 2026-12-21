#!/usr/bin/env python3
"""Collect every number shown on the project page into docs/data/results.json, with its source."""
import glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.site.export_site_assets import mis  # noqa: E402

OUT = Path(sys.argv[1])
A = Path(sys.argv[2])  # asset build dir (crop_stats.json, gallery.json)

# Main-text Table 1 (revision 1, five seeds; params in thousands). Source: Manuscript sections/02_results_new.tex
T1 = {
    "in718": [
        ("Nearest", None, 4.45, 0.60, 1.00, 0.425, "interp"), ("Bicubic", None, 6.71, 0.99, 1.22, 0.432, "interp"),
        ("SLERP", None, 6.16, 1.00, 0.88, 0.442, "interp"), ("Symm-SLERP", None, 4.92, 0.65, 0.86, 0.477, "interp"),
        ("Atindama", 25784, 7.14, 0.42, 2.82, 0.400, "learned"), ("Q-RBSA", 6175, 3.05, 0.12, 0.76, 0.665, "learned"),
        ("QEDSR", 1815, 2.68, 0.01, 0.60, 0.626, "learned"), ("EDSR", 7241, 2.59, 0.04, 0.61, 0.647, "learned"),
        ("RCAN", 15594, 2.52, 0.04, 0.65, 0.678, "learned"), ("SAN", 15862, 2.62, 0.03, 0.61, 0.640, "learned"),
        ("HAN", 16073, 2.63, 0.05, 0.62, 0.643, "learned"), ("SG-SRAN", 27, 2.57, 0.04, 0.58, 0.668, "ours"),
    ],
    "ti64": [
        ("Nearest", None, 13.85, None, 0.68, 0.544, "interp"), ("Bicubic", None, 20.96, None, 11.68, 0.611, "interp"),
        ("SLERP", None, 20.72, None, 11.39, 0.605, "interp"), ("Symm-SLERP", None, 14.94, None, 7.22, 0.561, "interp"),
        ("Atindama", 25784, 20.76, 0.47, 13.03, 0.618, "learned"), ("Q-RBSA", 6175, 10.36, 0.09, 1.00, 0.620, "learned"),
        ("QEDSR", 1815, 10.09, 0.03, 0.66, 0.619, "learned"), ("EDSR", 7241, 11.72, 3.55, 3.34, 0.609, "learned"),
        ("RCAN", 15594, 10.74, 0.69, 1.88, 0.613, "learned"), ("SAN", 15862, 10.27, 0.15, 1.18, 0.621, "learned"),
        ("HAN", 16073, 10.64, 0.64, 1.79, 0.624, "learned"), ("SG-SRAN", 27, 9.54, 0.12, 0.48, 0.639, "ours"),
    ],
}
# Table 3 zero-shot (mean deg, boundary F1). Source: tables/table3_zero_shot.tex
ZS = {
    "coni": {"label": "IN718 → CoNi (FCC)", "rows": [("Nearest", 2.85, 0.405), ("QEDSR", 1.66, 0.628), ("RCAN", 1.66, 0.640),
                                                    ("SAN", 1.62, 0.631), ("HAN", 1.68, 0.675), ("SG-SRAN", 1.58, 0.683)]},
    "tial": {"label": "Ti-6Al-4V → Ti-Al (HCP)", "rows": [("Nearest", 2.21, 0.393), ("QEDSR", 1.68, 0.536), ("RCAN", 5.15, 0.456),
                                                         ("SAN", 1.99, 0.514), ("HAN", 3.07, 0.470), ("SG-SRAN", 1.21, 0.630)]},
}
# Extended Data Table 6 (training-set size; seed 42, equal optimizer steps), all three methods, 100-1%.
# Same row selection as analysis/reviewer_trainsize_watch.py: eqsteps rows preferred, seed-43 checks excluded,
# IN718 SG-SRAN from the shared-configuration (C1) model.
def _trainsize():
    patches = {"in718": {100: 1174, 50: 587, 25: 294, 10: 117, 5: 59, 2: 23, 1: 12},
               "ti64": {100: 581, 50: 290, 25: 145, 10: 58, 5: 29, 2: 12, 1: 6}}
    out = {}
    for mat, key in (("in718", "fcc_in718"), ("ti64", "hcp_ti6al4v")):
        rows = json.load(open(ROOT / f"analysis/out/reviewer_trainsize_score/{key}.json"))
        if mat == "in718":
            rows = [r for r in rows if not r["method"].startswith("SG-SRAN")] + json.load(
                open(ROOT / "analysis/out/reviewer_unified_C1/u3_7_ed_table7_trainsize/fcc_in718_C1.json"))
        best = {}
        for r in rows:
            m = r["method"].replace(" eqsteps", "")
            if "seed" in m:
                continue
            k = (m, r["train_pct"])
            if k not in best or "eqsteps" in r["method"]:
                best[k] = r
        for m, slug in (("SG-SRAN", "sgsran"), ("RCAN", "rcan"), ("QEDSR", "qedsr")):
            out[f"{mat}_{slug}"] = [{"pct": p, "patches": patches[mat][p], "mean": round(best[(m, p)]["mean_err_deg"], 3),
                                     "bf1": round(best[(m, p)]["boundary_f1"], 3), "in_paper": True}
                                    for p in (100, 50, 25, 10, 5, 2, 1)]
    return out


train = _trainsize()

# full slice x=104 (held-out test slice): SG-SRAN vs nearest from the 4x4-subsampled slice
org = np.load(glob.glob("/data/home/umang/Materials/Materials_data_mount/datasets/IN718_QSR_x4/Test/Original_Data/*_x_block_104.npy")[0]).astype(np.float32)
sr = np.load("/data3/umang/site_build/sr_volume/sr_x104.npy").astype(np.float32)
near = np.repeat(np.repeat(org[::4, ::4], 4, 0), 4, 1)[: org.shape[0], : org.shape[1]]
slice104 = {"sgsran_mean": round(float(mis(sr, org).mean()), 2), "nearest_mean": round(float(mis(near, org).mean()), 2),
            "shape": list(org.shape[:2])}

res = {
    "table1": {k: [dict(zip(["method", "params_k", "mean", "sd", "median", "bf1", "kind"], r)) for r in v] for k, v in T1.items()},
    "zero_shot": {k: {"label": v["label"], "rows": [dict(zip(["method", "mean", "bf1"], r)) for r in v["rows"]]} for k, v in ZS.items()},
    "train_size": train,
    "stagewise": json.load(open(ROOT / "analysis/out/reviewer_unified_C1/u3_9_u4_5_stagewise/stagewise_numbers.json")),
    "crop": json.load(open(A / "data/crop_stats.json")),
    "gallery": json.load(open(A / "data/gallery.json")),
    "slice104": slice104,
    "params": {"sgsran_in718": 27076, "sgsran_ti64": 27355, "rcan": 15594000},
    "decode_seconds_per_patch": 6.95, "encode_plus_backbone_ms": 14,
}
res["stagewise"].pop("checkpoint", None)
res["crop"].pop("checkpoint", None)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(slice104))
