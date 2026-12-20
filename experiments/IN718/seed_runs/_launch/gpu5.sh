#!/bin/bash
# GPU 5: 6 jobs, est 12.2 h
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START rcan s42 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/rcan_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s42 --config config.json --gpu 5 > experiments/IN718/seed_runs/rcan_4x4_s42/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/rcan_4x4_s42/STATUS || echo FAILED > experiments/IN718/seed_runs/rcan_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END rcan s42 -> $(cat experiments/IN718/seed_runs/rcan_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START san s44 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/san_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s44 --config config.json --gpu 5 > experiments/IN718/seed_runs/san_4x4_s44/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/san_4x4_s44/STATUS || echo FAILED > experiments/IN718/seed_runs/san_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END san s44 -> $(cat experiments/IN718/seed_runs/san_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s46 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/qrbsa_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/qrbsa_4x4_s46 --config config.json --gpu 5 > experiments/IN718/seed_runs/qrbsa_4x4_s46/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/qrbsa_4x4_s46/STATUS || echo FAILED > experiments/IN718/seed_runs/qrbsa_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s46 -> $(cat experiments/IN718/seed_runs/qrbsa_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s43 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/atindama_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/IN718/seed_runs/atindama_4x4_s43 --config config.json --gpu 5 > experiments/IN718/seed_runs/atindama_4x4_s43/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/atindama_4x4_s43/STATUS || echo FAILED > experiments/IN718/seed_runs/atindama_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END atindama s43 -> $(cat experiments/IN718/seed_runs/atindama_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s42 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/edsr_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s42 --config config.json --gpu 5 > experiments/IN718/seed_runs/edsr_4x4_s42/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/edsr_4x4_s42/STATUS || echo FAILED > experiments/IN718/seed_runs/edsr_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END edsr s42 -> $(cat experiments/IN718/seed_runs/edsr_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s42 (gpu 5)"
echo RUNNING > experiments/IN718/seed_runs/qedsr_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s42 --config config.json --gpu 5 > experiments/IN718/seed_runs/qedsr_4x4_s42/train.out 2>&1 && echo DONE > experiments/IN718/seed_runs/qedsr_4x4_s42/STATUS || echo FAILED > experiments/IN718/seed_runs/qedsr_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s42 -> $(cat experiments/IN718/seed_runs/qedsr_4x4_s42/STATUS)"
