#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START han s42 gpu0"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/han_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/han_4x4_s42 --config config.json --gpu 0 > experiments/Ti_Al_1pct/seed_runs/han_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/han_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/han_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END han s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/han_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START rcan s44 gpu0"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44 --config config.json --gpu 0 > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END rcan s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START san s46 gpu0"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/san_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s46 --config config.json --gpu 0 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END san s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s44 gpu0"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44 --config config.json --gpu 0 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END atindama s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s46 gpu0"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46 --config config.json --gpu 0 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END edsr s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s46/STATUS)"
