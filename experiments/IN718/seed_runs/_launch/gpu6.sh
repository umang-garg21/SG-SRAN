#!/bin/bash
# GPU 6: 6 jobs, est 11.8 h
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START rcan s43 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/rcan_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s43 --config config.json --gpu 6 > experiments/IN718/seed_runs/rcan_4x4_s43/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/rcan_4x4_s43/STATUS || echo FAILED > experiments/IN718/seed_runs/rcan_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END rcan s43 -> $(cat experiments/IN718/seed_runs/rcan_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START san s45 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/san_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s45 --config config.json --gpu 6 > experiments/IN718/seed_runs/san_4x4_s45/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/san_4x4_s45/STATUS || echo FAILED > experiments/IN718/seed_runs/san_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END san s45 -> $(cat experiments/IN718/seed_runs/san_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s42 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/ocrp_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s42 --config config_new.json --gpu_ids 6 > experiments/IN718/seed_runs/ocrp_4x4_s42/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/ocrp_4x4_s42/STATUS || echo FAILED > experiments/IN718/seed_runs/ocrp_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s42 -> $(cat experiments/IN718/seed_runs/ocrp_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START ocrp s43 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/ocrp_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_iso_embedding_ocrp --exp_dir experiments/IN718/seed_runs/ocrp_4x4_s43 --config config_new.json --gpu_ids 6 > experiments/IN718/seed_runs/ocrp_4x4_s43/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/ocrp_4x4_s43/STATUS || echo FAILED > experiments/IN718/seed_runs/ocrp_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END ocrp s43 -> $(cat experiments/IN718/seed_runs/ocrp_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s44 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/atindama_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s44 --config config.json --gpu 6 > experiments/IN718/seed_runs/atindama_4x4_s44/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/atindama_4x4_s44/STATUS || echo FAILED > experiments/IN718/seed_runs/atindama_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END atindama s44 -> $(cat experiments/IN718/seed_runs/atindama_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s46 (gpu 6)"
echo RUNNING > experiments/IN718/seed_runs/edsr_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s46 --config config.json --gpu 6 > experiments/IN718/seed_runs/edsr_4x4_s46/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/edsr_4x4_s46/STATUS || echo FAILED > experiments/IN718/seed_runs/edsr_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END edsr s46 -> $(cat experiments/IN718/seed_runs/edsr_4x4_s46/STATUS)"
