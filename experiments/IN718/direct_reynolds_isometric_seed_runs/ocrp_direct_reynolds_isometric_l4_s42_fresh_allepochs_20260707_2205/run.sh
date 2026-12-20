#!/usr/bin/env bash
set -euo pipefail

cd /data/home/umang/Materials/Reynolds-QSR_paper

GPU_ID="${1:-5}"
EXP_DIR="experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205"

mkdir -p "$EXP_DIR/logs"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MPLCONFIGDIR=/tmp/matplotlib-in718-direct-reynolds-isometric-l4-s42-fresh-allepochs
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"

/data/home/umang/miniconda3/envs/material/bin/python \
  training/train_iso_embedding_ocrp.py \
  --exp_dir "$EXP_DIR" \
  --config config_new.json \
  --gpu_ids "$GPU_ID" \
  2>&1 | tee "$EXP_DIR/logs/train.log"
