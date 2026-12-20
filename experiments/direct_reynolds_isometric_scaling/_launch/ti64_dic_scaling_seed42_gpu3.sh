#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
echo "[$(date)] Ti64 scaling worker GPU 3 starting 2 runs"
echo "[$(date)] === Q-RBSA-adapted 2x2 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/ISTATUS
  echo "[$(date)] Q-RBSA-adapted 2x2: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/STATUS
    echo "[$(date)] Q-RBSA-adapted 2x2: training on GPU 3"
    CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42 --config config.json --skip_viz --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/STATUS
  else
    echo "[$(date)] Q-RBSA-adapted 2x2: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/ISTATUS
  echo "[$(date)] Q-RBSA-adapted 2x2: inference on GPU 3"
  CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qrbsa_x2_s42/STATUS
fi

echo "[$(date)] === QEDSR 8x8 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/ISTATUS
  echo "[$(date)] QEDSR 8x8: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/STATUS
    echo "[$(date)] QEDSR 8x8: training on GPU 3"
    CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42 --config config.json --skip_viz --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/STATUS
  else
    echo "[$(date)] QEDSR 8x8: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/ISTATUS
  echo "[$(date)] QEDSR 8x8: inference on GPU 3"
  CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x8_s42/STATUS
fi

touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu3.done
echo "[$(date)] Ti64 scaling worker GPU 3 done"
