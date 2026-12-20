#!/usr/bin/env python3
"""Set up the IN718 4x4 5-seed robustness study: 8 models x seeds {42..46} = 40 runs.

Creates per-seed experiment dirs (config copied, seed overridden), LPT-balances the
40 jobs across GPUs 0-6, and writes one launch script per GPU. Checkpoints land in
each run's own dir. Nothing touches the original experiments.
"""
import json, os, shutil, stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SR = ROOT / "experiments/IN718/seed_runs"
PY = "/data/home/umang/miniconda3/envs/material/bin/python"
SEEDS = [42, 43, 44, 45, 46]
GPUS = [0, 1, 2, 3, 4, 5, 6]

# name, src_exp_dir, src_config, trainer_module, gpu_flag, est_hours
MODELS = [
    ("edsr",     "experiments/IN718/edsr_4x4_01",                              "config.json",     "training.train_jangid_baseline",      "--gpu",     0.85),
    ("qedsr",    "experiments/IN718/qedsr_4x4_01",                             "config.json",     "training.train_jangid_baseline",      "--gpu",     0.85),
    ("qrbsa",    "experiments/IN718/qrbsa_4x4_300ep_01",                       "config.json",     "training.train_jangid_baseline",      "--gpu",     2.5),
    ("han",      "experiments/IN718/han_4x4_300ep_01",                         "config.json",     "training.train_jangid_baseline",      "--gpu",     3.5),
    ("rcan",     "experiments/IN718/rcan_4x4_300ep_01",                        "config.json",     "training.train_jangid_baseline",      "--gpu",     3.5),
    ("san",      "experiments/IN718/san_4x4_300ep_01",                         "config.json",     "training.train_jangid_baseline",      "--gpu",     3.5),
    ("atindama", "experiments/IN718/atindama_inpainting_4x4_01",               "config.json",     "training.train_atindama_inpainting",  "--gpu",     1.0),
    ("ocrp",     "experiments/IN718/iso_embedding_4x4_ocrp_anchorless_4x1clone_01", "config_new.json", "training.train_iso_embedding_ocrp", "--gpu_ids", 1.5),
]

jobs = []  # (est, name, seed, exp_dir, cfgname, module, gpu_flag)
for name, src, cfg, module, flag, est in MODELS:
    for seed in SEEDS:
        d = SR / f"{name}_4x4_s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "checkpoints").mkdir(exist_ok=True)
        cfg_d = json.load(open(ROOT / src / cfg))
        cfg_d["seed"] = seed
        if name == "han":
            cfg_d["lr"] = 1e-4  # HAN diverges (NaN) at 3e-4; stabilized at 1e-4 (matches SAN)
        json.dump(cfg_d, open(d / cfg, "w"), indent=2)
        jobs.append([est, name, seed, str(d.relative_to(ROOT)), cfg, module, flag])

# LPT: assign longest jobs first to least-loaded GPU
jobs.sort(key=lambda j: -j[0])
load = {g: 0.0 for g in GPUS}
queues = {g: [] for g in GPUS}
for j in jobs:
    g = min(GPUS, key=lambda x: load[x])
    queues[g].append(j)
    load[g] += j[0]

launch_dir = SR / "_launch"
launch_dir.mkdir(exist_ok=True)
for g in GPUS:
    lines = ["#!/bin/bash", f"# GPU {g}: {len(queues[g])} jobs, est {load[g]:.1f} h", "set -u", f"cd {ROOT}", ""]
    for est, name, seed, d, cfg, module, flag in queues[g]:
        run = f"{d}/.status"
        lines += [
            f'echo "[$(date +%H:%M:%S)] START {name} s{seed} (gpu {g})"',
            f'echo RUNNING > {d}/STATUS',
            f'{PY} -m {module} --exp_dir {d} --config {cfg} {flag} {g} > {d}/train.out 2>&1 '
            f'&& echo DONE > {d}/STATUS || echo FAILED > {d}/STATUS',
            f'echo "[$(date +%H:%M:%S)] END {name} s{seed} -> $(cat {d}/STATUS)"',
            "",
        ]
    p = launch_dir / f"gpu{g}.sh"
    p.write_text("\n".join(lines))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)

print(f"Created {len(jobs)} run dirs under {SR.relative_to(ROOT)}")
print(f"Estimated makespan (max GPU load): {max(load.values()):.1f} h\n")
print("GPU assignment:")
for g in GPUS:
    items = ", ".join(f"{n}s{s}" for _, n, s, *_ in queues[g])
    print(f"  gpu{g} ({load[g]:.1f}h): {items}")
print(f"\nLaunch scripts: {launch_dir.relative_to(ROOT)}/gpu0..gpu6.sh")
