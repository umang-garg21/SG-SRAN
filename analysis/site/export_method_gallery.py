#!/usr/bin/env python3
"""All-method comparison tiles (seed 42) for the project page.

IN718: test sample 0 (slice x=104, the slice used throughout the page; SG-SRAN = adopted model).
Ti-6Al-4V: the test patch whose SG-SRAN error is closest to the SG-SRAN test-set mean (a typical patch).
Writes IPF-Z and misorientation-error PNGs per method plus per-patch errors (deg) in gallery.json.
"""
import json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.site.export_site_assets import bicubic_up, err_rgb, hwc, norm, save_png  # noqa: E402
from utils.stage_probe_utils import quat_ang_err_deg  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402

E = ROOT / "experiments"
SETS = {
    "in718": {
        "sym": "Oh",
        "sgsran": E / "reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s42/inference/test_best",
        "base": {m: E / f"IN718/seed_runs/{d}_4x4_s42/inference/test" for m, d in
                 [("Atindama", "atindama"), ("Q-RBSA", "qrbsa"), ("QEDSR", "qedsr"), ("EDSR", "edsr"),
                  ("RCAN", "rcan"), ("SAN", "san"), ("HAN", "han")]},
        "sample": 0,
    },
    "ti64": {
        "sym": "D6h",
        "sgsran": E / "Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best",
        "base": {m: next((E / f"Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/{d}_s42/inference").iterdir())
                 for m, d in [("Atindama", "atindama"), ("Q-RBSA", "qrbsa"), ("QEDSR", "qedsr"), ("EDSR", "edsr"),
                              ("RCAN", "rcan"), ("SAN", "san"), ("HAN", "han")]},
        "sample": None,
    },
}


def load(d, i, kind):
    return norm(hwc(np.load(Path(d) / f"sr_quaternions/sample_{i:06d}_{kind}.npy")))


def main(out):
    out = Path(out)
    meta = {}
    for name, s in SETS.items():
        sym = resolve_symmetry(s["sym"])
        mis = lambda a, b: quat_ang_err_deg(torch.from_numpy(a), torch.from_numpy(b), sym=sym).numpy()
        ipf = lambda q: (np.clip(render_ipf_rgb(q, sym, "Z"), 0, 1) * 255).astype(np.uint8)
        i = s["sample"]
        if i is None:
            n = len(list((s["sgsran"] / "sr_quaternions").glob("*_sr.npy")))
            e = np.array([mis(load(s["sgsran"], k, "sr"), load(s["sgsran"], k, "hr")).mean() for k in range(n)])
            i = int(np.argmin(np.abs(e - e.mean())))
            meta[f"{name}_selection"] = {"sgsran_test_mean_seed42": float(e.mean()), "picked_sample": i, "picked_err": float(e[i])}
        hr, lr = load(s["sgsran"], i, "hr"), load(s["sgsran"], i, "lr")
        methods = {"Nearest": np.repeat(np.repeat(lr, 4, 0), 4, 1), "Bicubic": bicubic_up(lr)}
        for m, d in s["base"].items():
            assert np.allclose(np.abs((load(d, i, "hr") * hr).sum(-1)), 1, atol=1e-3), f"{name} {m} sample order"
            methods[m] = load(d, i, "sr")
        methods["SG-SRAN"] = load(s["sgsran"], i, "sr")
        d_out = out / f"gallery_{name}"; d_out.mkdir(parents=True, exist_ok=True)
        save_png(ipf(hr), d_out / "hr.png"); save_png(ipf(lr), d_out / "lr.png")
        keep = np.zeros(hr.shape[:2], bool); keep[::4, ::4] = True
        save_png(ipf(hr) * keep[..., None], d_out / "lr_sparse.png")
        rows = []
        for m, q in methods.items():
            e = mis(q, hr)
            slug = m.lower().replace("-", "")
            save_png(ipf(q), d_out / f"{slug}.png"); save_png(err_rgb(e), d_out / f"err_{slug}.png")
            rows.append({"method": m, "slug": slug, "mean_deg": round(float(e.mean()), 2), "median_deg": round(float(np.median(e)), 2)})
        meta[name] = {"sample": i, "rows": rows}
        print(name, i, [(r["method"], r["mean_deg"]) for r in rows])
    (out / "data").mkdir(exist_ok=True, parents=True)
    (out / "data/gallery.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
