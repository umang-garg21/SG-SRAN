"""Clone IN718 SG-SRAN configs (scaling x2/x8, no-routing controls, training-size subsets) into the
unified configuration shared with Ti-6Al-4V. Only the model block changes; data, schedule and seed are kept.

Usage: python analysis/reviewer_make_unified_configs.py {C1|C2} [--write]
C1 = 5x5 window, 5 deg, Ti-6Al-4V conv block.  C2 = 5x5 window, 5 deg, IN718 conv block.
Outputs: experiments/reviewer_unified_<C>/IN718/<run>/config_new.json (folder is a symlink to /data3).
"""
import json, sys, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN = {"window_size": 5, "cluster_window_size": 5, "cluster_threshold_deg": 5.0,
       "cluster_feature_l2_threshold": math.radians(5.0)}  # 0.0872665, as in the Ti-6Al-4V config
CONV_C1 = {"lr_conv1_kernel_size": 3, "hr_conv1_kernel_size": 3, "hr_conv2_kernel_size": 3, "hr_conv3_kernel_size": 3,
           "hr_conv1_residual_weight": 0.2, "hr_conv2_residual_weight": 0.0, "hr_conv3_residual_weight": 0.0,
           "use_hr_conv2": False}
SKIP_SUBTREES = ("note", "ablation", "reviewer", "rerun", "changed")

SOURCES = {}
for s in (42, 43, 44, 45, 46):
    for kind in ("bicubic", "nearest"):
        SOURCES[f"no_routing_{kind}_s{s}"] = f"experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_{kind}_s{s}"
for x in ("x2", "x8"):
    SOURCES[f"scaling_{x}_s42"] = f"experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_{x}_s42"
for p in ("50pct_s42", "25pct_s42", "10pct_eqsteps_s42", "5pct_eqsteps_s42", "2pct_s42", "1pct_s42"):
    SOURCES[f"train{p}"] = f"experiments/reviewer_trainsize/IN718/sgsran_train{p}"


def apply(d, upd):
    n = 0
    for k, v in d.items():
        if isinstance(v, dict):
            if not any(s in k for s in SKIP_SUBTREES):
                n += apply(v, upd)
        elif k in upd:
            d[k] = upd[k]; n += 1
    return n


def main():
    cfg_name, write = sys.argv[1], "--write" in sys.argv
    upd = dict(WIN); upd.update(CONV_C1 if cfg_name == "C1" else {})
    out_root = ROOT / f"experiments/reviewer_unified_{cfg_name}/IN718"
    for name, src in SOURCES.items():
        src_dir = ROOT / src
        c = json.loads((src_dir / "config_new.json").read_text())
        n = apply(c, upd)
        new_dir = out_root / name
        rel_new = str(new_dir.relative_to(ROOT))
        s = json.dumps(c)
        for a in (str(src_dir), src):
            s = s.replace(a + "/", rel_new + "/" if not a.startswith("/") else str(new_dir) + "/").replace(a + '"', (str(new_dir) if a.startswith("/") else rel_new) + '"')
        assert src_dir.name not in s.replace(f'"{src_dir.name}', ""), f"leftover source path in {name}"
        c = json.loads(s)
        c["reviewer_unified"] = {"config": cfg_name, "source": src, "changed": upd}
        for k in ("checkpoints_dir",):
            v = c.get(k, "")
            assert not v or str(new_dir) in v or rel_new in v, (name, k, v)
        print(f"{name}: {n} model keys set; ckpt={c.get('checkpoints_dir','(default)')}; epochs={c.get('epochs')} seed={c.get('seed')}")
        if write:
            new_dir.mkdir(parents=True, exist_ok=True)
            (new_dir / "config_new.json").write_text(json.dumps(c, indent=2) + "\n")


if __name__ == "__main__":
    main()
