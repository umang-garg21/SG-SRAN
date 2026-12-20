#!/bin/bash
# GPU 0: 5 jobs, est 12.3 h
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s42 (gpu 0)"
echo RUNNING > experiments/IN718/seed_runs/han_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/han_4x4_s42 --config config.json --gpu 0 > experiments/IN718/seed_runs/han_4x4_s42/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/han_4x4_s42/STATUS || echo FAILED > experiments/IN718/seed_runs/han_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END han s42 -> $(cat experiments/IN718/seed_runs/han_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START rcan s44 (gpu 0)"
echo RUNNING > experiments/IN718/seed_runs/rcan_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s44 --config config.json --gpu 0 > experiments/IN718/seed_runs/rcan_4x4_s44/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/rcan_4x4_s44/STATUS || echo FAILED > experiments/IN718/seed_runs/rcan_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END rcan s44 -> $(cat experiments/IN718/seed_runs/rcan_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START san s46 (gpu 0)"
echo RUNNING > experiments/IN718/seed_runs/san_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s46 --config config.json --gpu 0 > experiments/IN718/seed_runs/san_4x4_s46/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/san_4x4_s46/STATUS || echo FAILED > experiments/IN718/seed_runs/san_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END san s46 -> $(cat experiments/IN718/seed_runs/san_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s45 (gpu 0)"
echo RUNNING > experiments/IN718/seed_runs/atindama_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s45 --config config.json --gpu 0 > experiments/IN718/seed_runs/atindama_4x4_s45/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/atindama_4x4_s45/STATUS || echo FAILED > experiments/IN718/seed_runs/atindama_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END atindama s45 -> $(cat experiments/IN718/seed_runs/atindama_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s43 (gpu 0)"
echo RUNNING > experiments/IN718/seed_runs/qedsr_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s43 --config config.json --gpu 0 > experiments/IN718/seed_runs/qedsr_4x4_s43/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/qedsr_4x4_s43/STATUS || echo FAILED > experiments/IN718/seed_runs/qedsr_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s43 -> $(cat experiments/IN718/seed_runs/qedsr_4x4_s43/STATUS)"
