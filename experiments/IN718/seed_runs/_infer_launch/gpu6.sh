#!/bin/bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/seed_runs/qrbsa_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qrbsa s43"; else
echo "[$(date +%H:%M:%S)] INFER qrbsa s43 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/qrbsa_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/qrbsa_4x4_s43/inference/test --gpu 6 > experiments/IN718/seed_runs/qrbsa_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/qrbsa_4x4_s43/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/qrbsa_4x4_s43/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/qrbsa_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qrbsa s45"; else
echo "[$(date +%H:%M:%S)] INFER qrbsa s45 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/qrbsa_4x4_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/qrbsa_4x4_s45/inference/test --gpu 6 > experiments/IN718/seed_runs/qrbsa_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/qrbsa_4x4_s45/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/qrbsa_4x4_s45/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/han_4x4_s42/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP han s42"; else
echo "[$(date +%H:%M:%S)] INFER han s42 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/han_4x4_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/han_4x4_s42/inference/test --gpu 6 > experiments/IN718/seed_runs/han_4x4_s42/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/han_4x4_s42/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/han_4x4_s42/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/han_4x4_s44/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP han s44"; else
echo "[$(date +%H:%M:%S)] INFER han s44 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/han_4x4_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/han_4x4_s44/inference/test --gpu 6 > experiments/IN718/seed_runs/han_4x4_s44/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/han_4x4_s44/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/han_4x4_s44/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/han_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP han s46"; else
echo "[$(date +%H:%M:%S)] INFER han s46 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/han_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/han_4x4_s46/inference/test --gpu 6 > experiments/IN718/seed_runs/han_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/han_4x4_s46/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/han_4x4_s46/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/rcan_4x4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP rcan s43"; else
echo "[$(date +%H:%M:%S)] INFER rcan s43 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/rcan_4x4_s43/inference/test --gpu 6 > experiments/IN718/seed_runs/rcan_4x4_s43/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/rcan_4x4_s43/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/rcan_4x4_s43/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/rcan_4x4_s45/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP rcan s45"; else
echo "[$(date +%H:%M:%S)] INFER rcan s45 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/rcan_4x4_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/rcan_4x4_s45/inference/test --gpu 6 > experiments/IN718/seed_runs/rcan_4x4_s45/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/rcan_4x4_s45/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/rcan_4x4_s45/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/san_4x4_s42/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP san s42"; else
echo "[$(date +%H:%M:%S)] INFER san s42 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/san_4x4_s42/inference/test --gpu 6 > experiments/IN718/seed_runs/san_4x4_s42/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/san_4x4_s42/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/san_4x4_s42/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/san_4x4_s44/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP san s44"; else
echo "[$(date +%H:%M:%S)] INFER san s44 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/san_4x4_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/san_4x4_s44/inference/test --gpu 6 > experiments/IN718/seed_runs/san_4x4_s44/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/san_4x4_s44/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/san_4x4_s44/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/edsr_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP edsr s46"; else
echo "[$(date +%H:%M:%S)] INFER edsr s46 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/edsr_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/edsr_4x4_s46/inference/test --gpu 6 > experiments/IN718/seed_runs/edsr_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/edsr_4x4_s46/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/edsr_4x4_s46/ISTATUS
fi

if [ "$(cat experiments/IN718/seed_runs/qedsr_4x4_s46/ISTATUS 2>/dev/null)" = IDONE ]; then echo "SKIP qedsr s46"; else
echo "[$(date +%H:%M:%S)] INFER qedsr s46 gpu6"
/data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_jangid_baseline --exp_dir experiments/IN718/seed_runs/qedsr_4x4_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/seed_runs/qedsr_4x4_s46/inference/test --gpu 6 > experiments/IN718/seed_runs/qedsr_4x4_s46/infer.out 2>&1 && echo IDONE > experiments/IN718/seed_runs/qedsr_4x4_s46/ISTATUS || echo IFAILED > experiments/IN718/seed_runs/qedsr_4x4_s46/ISTATUS
fi
