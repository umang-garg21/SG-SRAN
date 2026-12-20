"""Five-seed full metric panel: IN718 SG-SRAN 5x5 window / 5 deg cluster vs published 9x9 / 2 deg."""
import csv, json, statistics as st
from pathlib import Path
O = Path("analysis/out/reviewer_in718_w5c5_full_panel")
M = [("mis_mean_deg","Mean (deg)"),("mis_median_deg","Median (deg)"),("p68_deg","p68 (deg)"),("p95_deg","p95 (deg)"),
     ("boundary_f1","Boundary F1"),("boundary_precision","Boundary precision"),("boundary_recall","Boundary recall"),
     ("composition_f1","Composition F1"),("interior_mean_deg","Interior mean (deg)"),("boundary_band_mean_deg","Boundary-band mean (deg)"),
     ("psnr_ipf_xyz_db","PSNR IPF (dB)"),("ssim_ipf_xyz","SSIM IPF")]
rows = []
for cfg in ("w9c2", "w5c5"):
    for s in (42, 43, 44, 45, 46):
        d = json.loads((O / f"{cfg}_s{s}.json").read_text())["summary"]
        rows.append({"config": cfg, "seed": s, **{k: d[k] for k, _ in M}})
with open(O / "per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
agg = {}
print(f"{'metric':26s} {'9x9/2deg (published)':>22s} {'5x5/5deg':>22s}  delta")
for k, name in M:
    a = [r[k] for r in rows if r["config"] == "w9c2"]; b = [r[k] for r in rows if r["config"] == "w5c5"]
    agg[k] = {"w9c2_mean": st.mean(a), "w9c2_sd": st.stdev(a), "w5c5_mean": st.mean(b), "w5c5_sd": st.stdev(b)}
    print(f"{name:26s} {st.mean(a):12.4f} ± {st.stdev(a):.4f} {st.mean(b):12.4f} ± {st.stdev(b):.4f}  {st.mean(b)-st.mean(a):+.4f}")
(O / "aggregate.json").write_text(json.dumps(agg, indent=2))
