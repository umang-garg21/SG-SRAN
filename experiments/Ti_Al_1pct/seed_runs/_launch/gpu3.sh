#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s45 gpu3"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/han_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/han_4x4_s45 --config config.json --gpu 3 > experiments/Ti_Al_1pct/seed_runs/han_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/han_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/han_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END han s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/han_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START san s42 gpu3"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/san_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s42 --config config.json --gpu 3 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END san s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s44 gpu3"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44 --config config.json --gpu 3 > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s46 gpu3"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46 --config config_new.json --gpu_ids 3 > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/ocrp_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s45 gpu3"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45 --config config.json --gpu 3 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END edsr s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s45/STATUS)"
