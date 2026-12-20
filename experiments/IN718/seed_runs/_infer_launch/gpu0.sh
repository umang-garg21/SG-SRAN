#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/seed_runs/ocrp_4x4_s42/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP ocrp s42"; else
echo "[$(date +%H:%M:%S)] INFER ocrp s42 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/ocrp_4x4_s42/inference/test --gpu 0 > experiments/IN718/seed_runs/ocrp_4x4_s42/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/ocrp_4x4_s42/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/ocrp_4x4_s42/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/san_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP san s45"; else
echo "[$(date +%H:%M:%S)] INFER san s45 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/san_4x4_s45/inference/test --gpu 0 > experiments/IN718/seed_runs/san_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/san_4x4_s45/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/san_4x4_s45/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/atindama_4x4_s42/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP atindama s42"; else
echo "[$(date +%H:%M:%S)] INFER atindama s42 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/atindama_4x4_s42/inference/test --gpu 0 > experiments/IN718/seed_runs/atindama_4x4_s42/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/atindama_4x4_s42/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/atindama_4x4_s42/ISTATUS
fi
