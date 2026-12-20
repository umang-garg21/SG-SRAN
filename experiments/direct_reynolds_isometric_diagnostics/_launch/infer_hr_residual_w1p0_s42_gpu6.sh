#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper
if [ "$(cat experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/ISTATUS 2>/dev/null)" = IDONE ]; then
  echo "SKIP infer hr_residual_w1p0_s42"
else
  echo "[$(date +%F_%T)] INFER hr_residual_w1p0_s42 gpu6"
  /data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/inference/test_best --gpu_ids 6 --skip_ipf > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/logs/infer_test_best.log 2>&1 && echo IDONE > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/ISTATUS || echo IFAILED > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/ISTATUS
fi
