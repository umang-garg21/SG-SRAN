#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper
if [ "$(cat experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ISTATUS 2>/dev/null)" = IDONE ]; then
  echo "SKIP infer mass_power_0p5"
else
  echo "[$(date +%F_%T)] INFER mass_power_0p5 gpu1"
  /data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/inference/test_best --gpu_ids 1 --skip_ipf > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/logs/infer_test_best.log 2>&1 && echo IDONE > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ISTATUS || echo IFAILED > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ISTATUS
fi
