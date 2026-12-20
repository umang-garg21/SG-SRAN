#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/logs
echo "[$(date)] worker starting on GPU 6: worker_gpu6.sh"
echo "[$(date)] === QEDSR seed 43 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/inference/test_best/summary.json ]]; then
  echo "[$(date)] QEDSR seed 43: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/checkpoints/best_model.pt ]]; then
    echo "[$(date)] QEDSR seed 43: training on GPU 6"
    CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43 --config config.json --skip_viz --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/logs/train.log 2>&1
    touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/logs/train.done
  else
    echo "[$(date)] QEDSR seed 43: best checkpoint exists; skipping training."
  fi
  echo "[$(date)] QEDSR seed 43: inference on GPU 6"
  CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/logs/infer.log 2>&1
  touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/qedsr_s43/logs/infer.done
fi

echo "[$(date)] === Atindama seed 45 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/inference/test_best/summary.json ]]; then
  echo "[$(date)] Atindama seed 45: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/checkpoints/best_model.pt ]]; then
    echo "[$(date)] Atindama seed 45: training on GPU 6"
    CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45 --config config.json --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/logs/train.log 2>&1
    touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/logs/train.done
  else
    echo "[$(date)] Atindama seed 45: best checkpoint exists; skipping training."
  fi
  echo "[$(date)] Atindama seed 45: inference on GPU 6"
  CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/logs/infer.log 2>&1
  touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/atindama_s45/logs/infer.done
fi

echo "[$(date)] === RCAN seed 42 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/inference/test_best/summary.json ]]; then
  echo "[$(date)] RCAN seed 42: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/checkpoints/best_model.pt ]]; then
    echo "[$(date)] RCAN seed 42: training on GPU 6"
    CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42 --config config.json --skip_viz --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/logs/train.log 2>&1
    touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/logs/train.done
  else
    echo "[$(date)] RCAN seed 42: best checkpoint exists; skipping training."
  fi
  echo "[$(date)] RCAN seed 42: inference on GPU 6"
  CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/logs/infer.log 2>&1
  touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/rcan_s42/logs/infer.done
fi

echo "[$(date)] === SAN seed 44 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/inference/test_best/summary.json ]]; then
  echo "[$(date)] SAN seed 44: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/checkpoints/best_model.pt ]]; then
    echo "[$(date)] SAN seed 44: training on GPU 6"
    CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44 --config config.json --skip_viz --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/logs/train.log 2>&1
    touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/logs/train.done
  else
    echo "[$(date)] SAN seed 44: best checkpoint exists; skipping training."
  fi
  echo "[$(date)] SAN seed 44: inference on GPU 6"
  CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/logs/infer.log 2>&1
  touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/san_s44/logs/infer.done
fi

echo "[$(date)] GPU 6 disabled for new work; HAN seed 46 rerouted to GPU 0."
touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu6.done
echo "[$(date)] worker done: worker_gpu6.sh"
exit 0

echo "[$(date)] === HAN seed 46 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/inference/test_best/summary.json ]]; then
  echo "[$(date)] HAN seed 46: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/checkpoints/best_model.pt ]]; then
    echo "[$(date)] HAN seed 46: training on GPU 6"
    CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46 --config config.json --skip_viz --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/logs/train.log 2>&1
    touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/logs/train.done
  else
    echo "[$(date)] HAN seed 46: best checkpoint exists; skipping training."
  fi
  echo "[$(date)] HAN seed 46: inference on GPU 6"
  CUDA_VISIBLE_DEVICES=6 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/logs/infer.log 2>&1
  touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46/logs/infer.done
fi

touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu6.done
echo "[$(date)] worker done: worker_gpu6.sh"
