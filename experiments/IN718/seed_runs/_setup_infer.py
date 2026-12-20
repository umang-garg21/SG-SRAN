#!/usr/bin/env python3
"""Generate per-GPU inference queues for all 40 seed runs."""
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SR = ROOT / "experiments/IN718/seed_runs"
PY = "/data/home/umang/miniconda3/envs/material/bin/python"
SEEDS = [42, 43, 44, 45, 46]
GPUS = [0, 1, 2, 3, 4, 5, 6]

# checkpoint to evaluate per model: SISR baselines converge (last==best) -> last;
# OCRP and Atindama overfit (best is an earlier epoch) -> best.
CKPT = {m: "best_model.pt" for m in
        ["edsr","qedsr","qrbsa","han","rcan","san","ocrp","atindama"]}  # best for all (user override)

# name -> (infer_module, config, est_min)
INFER = {
    "edsr":     ("inference.infer_jangid_baseline",    "config.json",     1.5),
    "qedsr":    ("inference.infer_jangid_baseline",    "config.json",     1.5),
    "qrbsa":    ("inference.infer_jangid_baseline",    "config.json",     2.0),
    "han":      ("inference.infer_jangid_baseline",    "config.json",     2.0),
    "rcan":     ("inference.infer_jangid_baseline",    "config.json",     2.0),
    "san":      ("inference.infer_jangid_baseline",    "config.json",     2.0),
    "atindama": ("inference.infer_atindama_inpainting","config.json",     1.5),
    "ocrp":     ("inference.infer_iso_embedding_sr_attn","config_new.json",18.0),
}

jobs = []
for name, (mod, cfg, est) in INFER.items():
    for seed in SEEDS:
        d = SR / f"{name}_4x4_s{seed}"
        jobs.append([est, name, seed, str(d.relative_to(ROOT)), cfg, mod])

jobs.sort(key=lambda j: -j[0])
load = {g: 0.0 for g in GPUS}
queues = {g: [] for g in GPUS}
for j in jobs:
    g = min(GPUS, key=lambda x: load[x])
    queues[g].append(j); load[g] += j[0]

ld = SR / "_infer_launch"; ld.mkdir(exist_ok=True)
for g in GPUS:
    lines = ["#!/bin/bash", "set -u", f"cd {ROOT}", ""]
    for est, name, seed, d, cfg, mod in queues[g]:
        out = f"{d}/inference/test"
        lines += [
            f'if [ "$(cat {d}/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP {name} s{seed}"; else',
            f'echo "[$(date +%H:%M:%S)] INFER {name} s{seed} gpu{g}"',
            f'{PY} -m {mod} --exp_dir {d} --config {cfg} --checkpoint {CKPT[name]} '
            f'--split Test --out_dir {out} --gpu {g} > {d}/infer.out 2>&1 '
            f'&& echo IDONE > {d}/ISTATUS || echo IFAILED > {d}/ISTATUS',
            "fi",
            "",
        ]
    p = ld / f"gpu{g}.sh"; p.write_text("\n".join(lines)); p.chmod(p.stat().st_mode | stat.S_IEXEC)

print(f"{len(jobs)} infer jobs; est makespan {max(load.values()):.0f} min")
for g in GPUS:
    print(f"  gpu{g} ({load[g]:.0f}m): " + ", ".join(f"{n}s{s}" for _,n,s,*_ in queues[g]))
