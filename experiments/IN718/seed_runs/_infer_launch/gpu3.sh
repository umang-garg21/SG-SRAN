#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/seed_runs/ocrp_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP ocrp s45"; else
echo "[$(date +%H:%M:%S)] INFER ocrp s45 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s45 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/ocrp_4x4_s45/inference/test --gpu 3 > experiments/IN718/seed_runs/ocrp_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/ocrp_4x4_s45/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/ocrp_4x4_s45/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/edsr_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP edsr s43"; else
echo "[$(date +%H:%M:%S)] INFER edsr s43 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/edsr_4x4_s43/inference/test --gpu 3 > experiments/IN718/seed_runs/edsr_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/edsr_4x4_s43/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/edsr_4x4_s43/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/qedsr_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qedsr s43"; else
echo "[$(date +%H:%M:%S)] INFER qedsr s43 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/qedsr_4x4_s43/inference/test --gpu 3 > experiments/IN718/seed_runs/qedsr_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/qedsr_4x4_s43/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/qedsr_4x4_s43/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/atindama_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP atindama s45"; else
echo "[$(date +%H:%M:%S)] INFER atindama s45 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/atindama_4x4_s45/inference/test --gpu 3 > experiments/IN718/seed_runs/atindama_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/atindama_4x4_s45/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/atindama_4x4_s45/ISTATUS
fi
