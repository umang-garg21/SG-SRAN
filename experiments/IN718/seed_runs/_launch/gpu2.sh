#!/bin/bash
# GPU 2: 6 jobs, est 12.7 h
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s44 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/han_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/han_4x4_s44 --config config.json --gpu 2 > experiments/IN718/seed_runs/han_4x4_s44/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/han_4x4_s44/STATUS || echo FAILED > experiments/IN718/seed_runs/han_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END han s44 -> $(cat experiments/IN718/seed_runs/han_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START rcan s46 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/rcan_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s46 --config config.json --gpu 2 > experiments/IN718/seed_runs/rcan_4x4_s46/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/rcan_4x4_s46/STATUS || echo FAILED > experiments/IN718/seed_runs/rcan_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END rcan s46 -> $(cat experiments/IN718/seed_runs/rcan_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s43 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/qrbsa_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/qrbsa_4x4_s43 --config config.json --gpu 2 > experiments/IN718/seed_runs/qrbsa_4x4_s43/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/qrbsa_4x4_s43/STATUS || echo FAILED > experiments/IN718/seed_runs/qrbsa_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s43 -> $(cat experiments/IN718/seed_runs/qrbsa_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s45 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/ocrp_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s45 --config config_new.json --gpu_ids 2 > experiments/IN718/seed_runs/ocrp_4x4_s45/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/ocrp_4x4_s45/STATUS || echo FAILED > experiments/IN718/seed_runs/ocrp_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s45 -> $(cat experiments/IN718/seed_runs/ocrp_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s44 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/edsr_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s44 --config config.json --gpu 2 > experiments/IN718/seed_runs/edsr_4x4_s44/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/edsr_4x4_s44/STATUS || echo FAILED > experiments/IN718/seed_runs/edsr_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END edsr s44 -> $(cat experiments/IN718/seed_runs/edsr_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s46 (gpu 2)"
echo RUNNING > experiments/IN718/seed_runs/qedsr_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s46 --config config.json --gpu 2 > experiments/IN718/seed_runs/qedsr_4x4_s46/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/qedsr_4x4_s46/STATUS || echo FAILED > experiments/IN718/seed_runs/qedsr_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s46 -> $(cat experiments/IN718/seed_runs/qedsr_4x4_s46/STATUS)"
