#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
pids=()
(
set -euo pipefail
echo '[worker] gpu 0 starting 5 jobs'
echo '[job] IN718 2x2 Atindama inpainting on gpu 0'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42 --config config.json --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/inference/test_best --max_visualizations 0 --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x2_s42/STATUS
fi
echo '[job] IN718 2x2 HAN on gpu 0'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42 --config config.json --gpu 0 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/inference/test_best --max_visualizations 0 --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x2_s42/STATUS
fi
echo '[job] IN718 8x8 SAN on gpu 0'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42 --config config.json --gpu 0 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/inference/test_best --max_visualizations 0 --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 RCAN on gpu 0'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42 --config config.json --gpu 0 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/inference/test_best --max_visualizations 0 --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 Q-RBSA-adapted on gpu 0'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42 --config config.json --gpu 0 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/inference/test_best --max_visualizations 0 --gpu 0 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x8_s42/STATUS
fi
echo '[worker] gpu 0 done'
) &
pids+=("$!")
(
set -euo pipefail
echo '[worker] gpu 1 starting 5 jobs'
echo '[job] IN718 2x2 EDSR on gpu 1'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42 --config config.json --gpu 1 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/inference/test_best --max_visualizations 0 --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x2_s42/STATUS
fi
echo '[job] IN718 8x8 Atindama inpainting on gpu 1'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42 --config config.json --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/inference/test_best --max_visualizations 0 --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/atindama_x8_s42/STATUS
fi
echo '[job] IN718 8x8 HAN on gpu 1'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42 --config config.json --gpu 1 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/inference/test_best --max_visualizations 0 --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/han_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 SAN on gpu 1'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42 --config config.json --gpu 1 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/inference/test_best --max_visualizations 0 --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 RCAN on gpu 1'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42 --config config.json --gpu 1 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/inference/test_best --max_visualizations 0 --gpu 1 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/rcan_x8_s42/STATUS
fi
echo '[worker] gpu 1 done'
) &
pids+=("$!")
(
set -euo pipefail
echo '[worker] gpu 2 starting 5 jobs'
echo '[job] IN718 2x2 QEDSR on gpu 2'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42 --config config.json --gpu 2 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x2_s42/STATUS
fi
echo '[job] IN718 8x8 EDSR on gpu 2'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42 --config config.json --gpu 2 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/edsr_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 Atindama inpainting on gpu 2'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42 --config config.json --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 HAN on gpu 2'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42 --config config.json --gpu 2 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 SAN on gpu 2'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42 --config config.json --gpu 2 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/inference/test_best --max_visualizations 0 --gpu 2 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/san_x8_s42/STATUS
fi
echo '[worker] gpu 2 done'
) &
pids+=("$!")
(
set -euo pipefail
echo '[worker] gpu 3 starting 5 jobs'
echo '[job] IN718 2x2 Q-RBSA-adapted on gpu 3'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42 --config config.json --gpu 3 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x2_s42/STATUS
fi
echo '[job] IN718 8x8 QEDSR on gpu 3'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42 --config config.json --gpu 3 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qedsr_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 EDSR on gpu 3'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42 --config config.json --gpu 3 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 Atindama inpainting on gpu 3'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42 --config config.json --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_atindama_inpainting.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/atindama_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 HAN on gpu 3'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42 --config config.json --gpu 3 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/inference/test_best --max_visualizations 0 --gpu 3 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/han_x8_s42/STATUS
fi
echo '[worker] gpu 3 done'
) &
pids+=("$!")
(
set -euo pipefail
echo '[worker] gpu 4 starting 4 jobs'
echo '[job] IN718 2x2 RCAN on gpu 4'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42 --config config.json --gpu 4 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/inference/test_best --max_visualizations 0 --gpu 4 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x2_s42/STATUS
fi
echo '[job] IN718 8x8 Q-RBSA-adapted on gpu 4'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42 --config config.json --gpu 4 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/inference/test_best --max_visualizations 0 --gpu 4 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/qrbsa_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 QEDSR on gpu 4'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42 --config config.json --gpu 4 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/inference/test_best --max_visualizations 0 --gpu 4 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 EDSR on gpu 4'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42 --config config.json --gpu 4 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 4 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x8_s42/STATUS
fi
echo '[worker] gpu 4 done'
) &
pids+=("$!")
(
set -euo pipefail
echo '[worker] gpu 6 starting 4 jobs'
echo '[job] IN718 2x2 SAN on gpu 6'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42 --config config.json --gpu 6 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/san_x2_s42/STATUS
fi
echo '[job] IN718 8x8 RCAN on gpu 6'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42 --config config.json --gpu 6 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/IN718/rcan_x8_s42/STATUS
fi
echo '[job] Ti_Al_1pct 2x2 Q-RBSA-adapted on gpu 6'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42 --config config.json --gpu 6 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qrbsa_x2_s42/STATUS
fi
echo '[job] Ti_Al_1pct 8x8 QEDSR on gpu 6'
set -euo pipefail
mkdir -p /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/logs
if [ -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/inference/test_best/summary.json ]; then
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/STATUS
fi
if [ ! -f /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/checkpoints/best_model.pt ] && [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/STATUS 2>/dev/null || true)" != "DONE" ]; then
  echo RUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/STATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/training/train_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42 --config config.json --gpu 6 --skip_viz > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/logs/train_scaling_seed42.log 2>&1
  echo TRAIN_DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/STATUS
fi
if [ "$(cat /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/ISTATUS 2>/dev/null || true)" != "IDONE" ]; then
  echo IRUNNING > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/ISTATUS
  /data/home/umang/miniconda3/envs/material/bin/python /data/home/umang/Materials/Reynolds-QSR_paper/inference/infer_jangid_baseline.py --exp_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42 --config config.json --checkpoint best_model.pt --split Test --out_dir /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/inference/test_best --max_visualizations 0 --gpu 6 > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/logs/infer_test_best_scaling_seed42.log 2>&1
  echo IDONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/ISTATUS
  echo DONE > /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/qedsr_x8_s42/STATUS
fi
echo '[worker] gpu 6 done'
) &
pids+=("$!")
for pid in "${pids[@]}"; do wait "$pid"; done
echo '[master] learned scaling jobs complete'
