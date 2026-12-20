#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s43 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/han_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/han_4x4_s43 --config config.json --gpu 1 > experiments/Ti_Al_1pct/seed_runs/han_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/han_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/han_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END han s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/han_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START rcan s45 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45 --config config.json --gpu 1 > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END rcan s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s42 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42 --config config.json --gpu 1 > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s44 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44 --config config_new.json --gpu_ids 1 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s43 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43 --config config.json --gpu 1 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END edsr s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s45 gpu1"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45 --config config.json --gpu 1 > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s45/STATUS)"
