#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s46 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/han_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/han_4x4_s46 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/han_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/han_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/han_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END han s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/han_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START san s43 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/san_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s43 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END san s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s45 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s45 -> $(cat experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s45/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s42 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END atindama s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s46 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END atindama s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s44 gpu4"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44 --config config.json --gpu 4 > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s44/STATUS)"
