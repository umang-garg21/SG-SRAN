#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "[$(date +%H:%M:%S)] START rcan s42 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END rcan s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/rcan_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START san s44 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/san_4x4_s44 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/STATUS
echo "[$(date +%H:%M:%S)] END san s44 -> $(cat experiments/Ti_Al_1pct/seed_runs/san_4x4_s44/STATUS)"

echo "[$(date +%H:%M:%S)] START qrbsa s46 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46/STATUS
echo "[$(date +%H:%M:%S)] END qrbsa s46 -> $(cat experiments/Ti_Al_1pct/seed_runs/qrbsa_4x4_s46/STATUS)"

echo "[$(date +%H:%M:%S)] START atindama s43 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_atindama_inpainting --exp_dir experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/STATUS
echo "[$(date +%H:%M:%S)] END atindama s43 -> $(cat experiments/Ti_Al_1pct/seed_runs/atindama_4x4_s43/STATUS)"

echo "[$(date +%H:%M:%S)] START edsr s42 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END edsr s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/edsr_4x4_s42/STATUS)"

echo "[$(date +%H:%M:%S)] START qedsr s42 gpu5"
echo RUNNING > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42/STATUS
/data/home/umang/miniconda3/envs/material/bin/python -m training.train_jangid_baseline --exp_dir experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42 --config config.json --gpu 5 > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42/train.out 2>&1 && echo DONE > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42/STATUS || echo FAILED > experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42/STATUS
echo "[$(date +%H:%M:%S)] END qedsr s42 -> $(cat experiments/Ti_Al_1pct/seed_runs/qedsr_4x4_s42/STATUS)"
