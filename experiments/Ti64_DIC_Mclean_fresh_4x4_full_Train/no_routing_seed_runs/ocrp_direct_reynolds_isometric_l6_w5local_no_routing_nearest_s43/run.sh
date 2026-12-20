#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
GPU_ID="${1:-0}"
EXP_DIR="experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43"
mkdir -p "$EXP_DIR/logs"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MPLCONFIGDIR=/tmp/matplotlib-no-routing-ti64-nearest-s43
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
echo "[train] Ti64 nearest s43 on gpu ${GPU_ID}"
/data/home/umang/miniconda3/envs/material/bin/python training/train_iso_embedding_ocrp.py \
  --exp_dir "$EXP_DIR" \
  --config config_new.json \
  --gpu_ids "$GPU_ID"
