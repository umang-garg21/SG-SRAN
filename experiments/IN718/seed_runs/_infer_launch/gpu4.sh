#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/seed_runs/ocrp_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP ocrp s46"; else
echo "[$(date +%H:%M:%S)] INFER ocrp s46 gpu4"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s46 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/ocrp_4x4_s46/inference/test --gpu 4 > experiments/IN718/seed_runs/ocrp_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/ocrp_4x4_s46/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/ocrp_4x4_s46/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/edsr_4x4_s44/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP edsr s44"; else
echo "[$(date +%H:%M:%S)] INFER edsr s44 gpu4"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/edsr_4x4_s44/inference/test --gpu 4 > experiments/IN718/seed_runs/edsr_4x4_s44/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/edsr_4x4_s44/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/edsr_4x4_s44/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/qedsr_4x4_s44/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qedsr s44"; else
echo "[$(date +%H:%M:%S)] INFER qedsr s44 gpu4"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/qedsr_4x4_s44/inference/test --gpu 4 > experiments/IN718/seed_runs/qedsr_4x4_s44/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/qedsr_4x4_s44/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/qedsr_4x4_s44/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/atindama_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP atindama s46"; else
echo "[$(date +%H:%M:%S)] INFER atindama s46 gpu4"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/atindama_4x4_s46/inference/test --gpu 4 > experiments/IN718/seed_runs/atindama_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/atindama_4x4_s46/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/atindama_4x4_s46/ISTATUS
fi
