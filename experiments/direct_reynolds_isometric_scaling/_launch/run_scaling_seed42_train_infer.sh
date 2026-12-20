#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
RUN_ID="${RUN_ID:-scaling_direct_reynolds_$(date +%Y%m%d_%H%M%S)}"
echo "[master] RUN_ID=$RUN_ID"
pids=()

(
  set -euo pipefail
  echo "[job] IN718 x2 train on gpu0"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/STATUS 2>/dev/null)" != "DONE" ]; then
    echo RUNNING > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/STATUS
    bash experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/run.sh 0 > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/logs/train_${RUN_ID}.log 2>&1
    echo TRAIN_DONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/STATUS
  fi
  echo "[job] IN718 x2 inference on gpu0"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/ISTATUS 2>/dev/null)" != "IDONE" ]; then
    echo IRUNNING > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/ISTATUS
    CUDA_VISIBLE_DEVICES=0 /data/home/umang/miniconda3/envs/material/bin/python inference/infer_iso_embedding_sr_attn.py \
      --exp_dir experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42 \
      --config config_new.json \
      --checkpoint best_model.pt \
      --split Test \
      --out_dir experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/inference/test_best \
      --skip_ipf \
      --gpu_ids 0 > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/logs/infer_test_best_${RUN_ID}.log 2>&1
    echo IDONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/ISTATUS
    echo DONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/STATUS
  fi
) &
pids+=("$!")

(
  set -euo pipefail
  echo "[job] IN718 x8 train on gpu1"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/STATUS 2>/dev/null)" != "DONE" ]; then
    echo RUNNING > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/STATUS
    bash experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/run.sh 1 > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/logs/train_${RUN_ID}.log 2>&1
    echo TRAIN_DONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/STATUS
  fi
  echo "[job] IN718 x8 inference on gpu1"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/ISTATUS 2>/dev/null)" != "IDONE" ]; then
    echo IRUNNING > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/ISTATUS
    CUDA_VISIBLE_DEVICES=1 /data/home/umang/miniconda3/envs/material/bin/python inference/infer_iso_embedding_sr_attn.py \
      --exp_dir experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42 \
      --config config_new.json \
      --checkpoint best_model.pt \
      --split Test \
      --out_dir experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/inference/test_best \
      --skip_ipf \
      --gpu_ids 1 > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/logs/infer_test_best_${RUN_ID}.log 2>&1
    echo IDONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/ISTATUS
    echo DONE > experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/STATUS
  fi
) &
pids+=("$!")

(
  set -euo pipefail
  echo "[job] Ti_Al_1pct x2 train on gpu2"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/STATUS 2>/dev/null)" != "DONE" ]; then
    echo RUNNING > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/STATUS
    bash experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/run.sh 2 > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/logs/train_${RUN_ID}.log 2>&1
    echo TRAIN_DONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/STATUS
  fi
  echo "[job] Ti_Al_1pct x2 inference on gpu2"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/ISTATUS 2>/dev/null)" != "IDONE" ]; then
    echo IRUNNING > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/ISTATUS
    CUDA_VISIBLE_DEVICES=2 /data/home/umang/miniconda3/envs/material/bin/python inference/infer_iso_embedding_sr_attn.py \
      --exp_dir experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42 \
      --config config_new.json \
      --checkpoint best_model.pt \
      --split Test \
      --out_dir experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/inference/test_best \
      --skip_ipf \
      --gpu_ids 2 > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/logs/infer_test_best_${RUN_ID}.log 2>&1
    echo IDONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/ISTATUS
    echo DONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/STATUS
  fi
) &
pids+=("$!")

(
  set -euo pipefail
  echo "[job] Ti_Al_1pct x8 train on gpu3"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/STATUS 2>/dev/null)" != "DONE" ]; then
    echo RUNNING > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/STATUS
    bash experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/run.sh 3 > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/logs/train_${RUN_ID}.log 2>&1
    echo TRAIN_DONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/STATUS
  fi
  echo "[job] Ti_Al_1pct x8 inference on gpu3"
  if [ "$(cat experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/ISTATUS 2>/dev/null)" != "IDONE" ]; then
    echo IRUNNING > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/ISTATUS
    CUDA_VISIBLE_DEVICES=3 /data/home/umang/miniconda3/envs/material/bin/python inference/infer_iso_embedding_sr_attn.py \
      --exp_dir experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42 \
      --config config_new.json \
      --checkpoint best_model.pt \
      --split Test \
      --out_dir experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/inference/test_best \
      --skip_ipf \
      --gpu_ids 3 > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/logs/infer_test_best_${RUN_ID}.log 2>&1
    echo IDONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/ISTATUS
    echo DONE > experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/STATUS
  fi
) &
pids+=("$!")

for pid in "${pids[@]}"; do wait "$pid"; done
echo "[master] scaling train/infer jobs complete"
