#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START rcan s43 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43 --config config.json --gpu 6 > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END rcan s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START san s45 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/san_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s45 --config config.json --gpu 6 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END san s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s42 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42 --config config_new.json --gpu_ids 6 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s43 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43 --config config_new.json --gpu_ids 6 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s45 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45 --config config.json --gpu 6 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END atindama s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s43 gpu6"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43 --config config.json --gpu 6 > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s43/STATUS)"
