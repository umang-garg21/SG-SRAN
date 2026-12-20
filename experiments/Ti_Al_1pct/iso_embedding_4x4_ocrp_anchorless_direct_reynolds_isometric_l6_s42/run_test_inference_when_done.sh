#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="experiments/Ti_Al_1pct/iso_embedding_4x4_ocrp_anchorless_direct_reynolds_isometric_l6_s42"
GPU_ID="${1:-0}"
TRAIN_SESSION="${2:-ti_direct_reynolds_isometric_l6_s42}"
TRAIN_LOG="$EXP_DIR/logs/train.log"
INFER_LOG="$EXP_DIR/logs/infer_test_best.log"

cd /data/home/umang/Materials/Reynolds-QSR_paper

echo "Waiting for clean training completion in $TRAIN_LOG"
while true; do
  if rg -q "Training complete\\." "$TRAIN_LOG"; then
    break
  fi
  if ! tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
    echo "Training session $TRAIN_SESSION ended before Training complete marker appeared." >&2
    exit 1
  fi
  sleep 60
done

if [[ ! -f "$EXP_DIR/checkpoints/best_model.pt" ]]; then
  echo "Missing checkpoint: $EXP_DIR/checkpoints/best_model.pt" >&2
  exit 1
fi

echo "Training complete; starting Test inference on GPU $GPU_ID"
CUDA_VISIBLE_DEVICES="$GPU_ID" \
MPLCONFIGDIR="/tmp/matplotlib-ti-direct-reynolds-isometric-l6-test" \
NUMBA_CACHE_DIR="/tmp/numba-ti-direct-reynolds-isometric-l6-test" \
/data/home/umang/miniconda3/envs/material/bin/python \
  inference/infer_iso_embedding_sr_attn.py \
  --exp_dir "$EXP_DIR" \
  --config config_new.json \
  --checkpoint best_model.pt \
  --split Test \
  --out_dir "$EXP_DIR/inference/test_best" \
  --viz_ref_dir ALL \
  --gpu_ids "$GPU_ID" 2>&1 | tee "$INFER_LOG"
