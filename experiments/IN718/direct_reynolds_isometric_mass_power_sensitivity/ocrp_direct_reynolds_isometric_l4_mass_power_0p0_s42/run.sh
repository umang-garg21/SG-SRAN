#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
GPU_ID="${1:-0}"
EXP_DIR="experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p0_s42"
mkdir -p "$EXP_DIR/logs"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MPLCONFIGDIR=/tmp/matplotlib-router-mass-power-mass_power_0p0
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
echo "[train] router mass-power 0.0 on gpu ${GPU_ID}"
/data/home/umang/miniconda3/envs/material/bin/python training/train_iso_embedding_ocrp.py \
  --exp_dir "$EXP_DIR" \
  --config config_new.json \
  --gpu_ids "$GPU_ID"
