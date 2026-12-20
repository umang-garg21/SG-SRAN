#!/usr/bin/env bash
set -euo pipefail

cd /data/home/umang/Materials/Reynolds-QSR_paper

EXP_DIR="/data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/han_s46"
LOG_DIR="${EXP_DIR}/logs"
OUT_DIR="${EXP_DIR}/inference/test_best"
DONE_MARK="/data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/han46_gpu0_reroute.done"

mkdir -p "${LOG_DIR}"
echo "[$(date)] HAN seed 46 reroute waiting for GPU 0 worker to finish."
while tmux has-session -t ti64_base5_g0 2>/dev/null; do
  sleep 60
done

if [[ -f "${OUT_DIR}/summary.json" ]]; then
  echo "[$(date)] HAN seed 46: summary exists; skipping."
else
  if [[ ! -f "${LOG_DIR}/train.done" ]]; then
    if [[ -f "${EXP_DIR}/checkpoints/last_checkpoint.pt" ]]; then
      echo "[$(date)] HAN seed 46: resuming training on GPU 0."
      CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
        /data/home/umang/miniconda3/envs/material/bin/python \
        /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py \
        --exp_dir "${EXP_DIR}" --config config.json --skip_viz --gpu 0 --resume \
        > "${LOG_DIR}/train_reroute_gpu0.log" 2>&1
    else
      echo "[$(date)] HAN seed 46: training fresh on GPU 0."
      CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
        /data/home/umang/miniconda3/envs/material/bin/python \
        /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py \
        --exp_dir "${EXP_DIR}" --config config.json --skip_viz --gpu 0 \
        > "${LOG_DIR}/train_reroute_gpu0.log" 2>&1
    fi
    touch "${LOG_DIR}/train.done"
  fi

  echo "[$(date)] HAN seed 46: inference on GPU 0."
  CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
    /data/home/umang/miniconda3/envs/material/bin/python \
    /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py \
    --exp_dir "${EXP_DIR}" --config config.json --checkpoint best_model.pt \
    --split Test --out_dir "${OUT_DIR}" --max_visualizations 0 --gpu 0 \
    > "${LOG_DIR}/infer_reroute_gpu0.log" 2>&1
  touch "${LOG_DIR}/infer.done"
fi

touch "${DONE_MARK}"
echo "[$(date)] HAN seed 46 reroute done."
