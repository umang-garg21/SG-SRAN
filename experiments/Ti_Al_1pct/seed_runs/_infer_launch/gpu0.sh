#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP ocrp s42"; else
echo "[$(date +%H:%M:%S)] INFER ocrp s42 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/inference/test --gpu 0 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP rcan s46"; else
echo "[$(date +%H:%M:%S)] INFER rcan s46 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46/inference/test --gpu 0 > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s46/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP edsr s43"; else
echo "[$(date +%H:%M:%S)] INFER edsr s43 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/inference/test --gpu 0 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qedsr s45"; else
echo "[$(date +%H:%M:%S)] INFER qedsr s45 gpu0"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/inference/test --gpu 0 > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/ISTATUS
fi
