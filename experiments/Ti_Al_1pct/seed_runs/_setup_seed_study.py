#!/usr/bin/env python3
"""Ti_Al_1pct 4x4 5-seed study: 8 models x seeds {42..46} = 40 runs.

Mirrors the IN718 study. Key guards: save_every set very high (only best+last
checkpoints, no epoch snapshots -> avoids disk blowout); HAN pinned to lr=1e-4.
"""
import json, stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SR = ROOT / "experiments/Ti_Al_1pct/seed_runs"
PY = "/data/home/umang/miniconda3/envs/material/bin/python"
SEEDS = [42, 43, 44, 45, 46]
GPUS = [0, 1, 2, 3, 4, 5, 6]

# name, src_exp, src_config, trainer_module, gpu_flag, est_hours
MODELS = [
    ("edsr",     "experiments/Ti_Al_1pct/edsr_4x4_01",                                 "config.json",     "training.train_jangid_baseline",     "--gpu",     0.5),
    ("qedsr",    "experiments/Ti_Al_1pct/qedsr_4x4_01",                                "config.json",     "training.train_jangid_baseline",     "--gpu",     0.5),
    ("qrbsa",    "experiments/Ti_Al_1pct/qrbsa_adapted_4x4_300ep_01",                  "config.json",     "training.train_jangid_baseline",     "--gpu",     1.5),
    ("han",      "experiments/Ti_Al_1pct/han_4x4_300ep_01",                            "config.json",     "training.train_jangid_baseline",     "--gpu",     2.0),
    ("rcan",     "experiments/Ti_Al_1pct/rcan_4x4_300ep_01",                           "config.json",     "training.train_jangid_baseline",     "--gpu",     2.0),
    ("san",      "experiments/Ti_Al_1pct/san_4x4_300ep_01",                            "config.json",     "training.train_jangid_baseline",     "--gpu",     2.0),
    ("atindama", "experiments/Ti_Al_1pct/atindama_inpainting_4x4_01",                  "config.json",     "training.train_atindama_inpainting", "--gpu",     0.6),
    ("ocrp",     "experiments/Ti_Al_1pct/iso_embedding_4x4_ocrp_anchorless_4x1clone_01","config_new.json", "training.train_iso_embedding_ocrp",  "--gpu_ids", 1.0),
]

jobs = []
for name, src, cfg, module, flag, est in MODELS:
    for seed in SEEDS:
        d = SR / f"{name}_4x4_s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "checkpoints").mkdir(exist_ok=True)
        c = json.load(open(ROOT / src / cfg))
        c["seed"] = seed
        c["save_every"] = 100000      # only best + last; no epoch_*.pt snapshots
        if "viz_every" in c:
            c["viz_every"] = 100000   # skip periodic viz (saves space/time)
        if name == "han":
            c["lr"] = 1e-4            # HAN stable at 1e-4 (already, enforce)
        json.dump(c, open(d / cfg, "w"), indent=2)
        jobs.append([est, name, seed, str(d.relative_to(ROOT)), cfg, module, flag])

jobs.sort(key=lambda j: -j[0])
load = {g: 0.0 for g in GPUS}; queues = {g: [] for g in GPUS}
for j in jobs:
    g = min(GPUS, key=lambda x: load[x]); queues[g].append(j); load[g] += j[0]

ld = SR / "_launch"; ld.mkdir(exist_ok=True)
for g in GPUS:
    lines = ["#!/bin/bash", "set -u", f"cd {ROOT}", ""]
    for est, name, seed, d, cfg, module, flag in queues[g]:
        lines += [
            f'echo "[$(date +%H:%M:%S)] START {name} s{seed} gpu{g}"',
            f'echo RUNNING > {d}/STATUS',
            f'{PY} -m {module} --exp_dir {d} --config {cfg} {flag} {g} > {d}/train.out 2>&1 '
            f'&& echo DONE > {d}/STATUS || echo FAILED > {d}/STATUS',
            f'echo "[$(date +%H:%M:%S)] END {name} s{seed} -> $(cat {d}/STATUS)"', "",
        ]
    p = ld / f"gpu{g}.sh"; p.write_text("\n".join(lines)); p.chmod(p.stat().st_mode | stat.S_IEXEC)

print(f"Created {len(jobs)} Ti run dirs; est makespan {max(load.values()):.1f} h")
for g in GPUS:
    print(f"  gpu{g} ({load[g]:.1f}h): " + ", ".join(f"{n}s{s}" for _, n, s, *_ in queues[g]))
