#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
echo "[$(date)] Ti64 scaling worker GPU 2 starting 4 runs"
echo "[$(date)] === QEDSR 2x2 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/ISTATUS
  echo "[$(date)] QEDSR 2x2: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/STATUS
    echo "[$(date)] QEDSR 2x2: training on GPU 2"
    CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42 --config config.json --skip_viz --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/STATUS
  else
    echo "[$(date)] QEDSR 2x2: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/ISTATUS
  echo "[$(date)] QEDSR 2x2: inference on GPU 2"
  CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/qedsr_x2_s42/STATUS
fi

echo "[$(date)] === Atindama inpainting 8x8 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/ISTATUS
  echo "[$(date)] Atindama inpainting 8x8: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/STATUS
    echo "[$(date)] Atindama inpainting 8x8: training on GPU 2"
    CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42 --config config.json --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/STATUS
  else
    echo "[$(date)] Atindama inpainting 8x8: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/ISTATUS
  echo "[$(date)] Atindama inpainting 8x8: inference on GPU 2"
  CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/atindama_x8_s42/STATUS
fi

echo "[$(date)] === EDSR 8x8 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/ISTATUS
  echo "[$(date)] EDSR 8x8: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/STATUS
    echo "[$(date)] EDSR 8x8: training on GPU 2"
    CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42 --config config.json --skip_viz --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/STATUS
  else
    echo "[$(date)] EDSR 8x8: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/ISTATUS
  echo "[$(date)] EDSR 8x8: inference on GPU 2"
  CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/edsr_x8_s42/STATUS
fi

echo "[$(date)] === OCRP w5-local 8x8 ==="
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/logs
if [[ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/inference/test_best/summary.json ]]; then
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/STATUS
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/ISTATUS
  echo "[$(date)] OCRP w5-local 8x8: summary exists; skipping."
else
  if [[ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/checkpoints/best_model.pt ]]; then
    echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/STATUS
    echo "[$(date)] OCRP w5-local 8x8: training on GPU 2"
    CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_iso_embedding_ocrp.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42 --config config_new.json --gpu_ids 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/logs/train_scaling_seed42.log 2>&1
    echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/STATUS
  else
    echo "[$(date)] OCRP w5-local 8x8: best checkpoint exists; skipping training."
  fi
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/ISTATUS
  echo "[$(date)] OCRP w5-local 8x8: inference on GPU 2"
  CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_iso_embedding_sr_attn.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/inference/test_best --skip_ipf --gpu_ids 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti64_DIC_Mclean_full_Train/ocrp_w5local_x8_s42/STATUS
fi

touch /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu2.done
echo "[$(date)] Ti64 scaling worker GPU 2 done"
