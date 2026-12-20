#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP ocrp s45"; else
echo "[$(date +%H:%M:%S)] INFER ocrp s45 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45/inference/test --gpu 3 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s45/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP san s44"; else
echo "[$(date +%H:%M:%S)] INFER san s44 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/inference/test --gpu 3 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP edsr s46"; else
echo "[$(date +%H:%M:%S)] INFER edsr s46 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/inference/test --gpu 3 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP atindama s43"; else
echo "[$(date +%H:%M:%S)] INFER atindama s43 gpu3"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/inference/test --gpu 3 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/ISTATUS
fi
