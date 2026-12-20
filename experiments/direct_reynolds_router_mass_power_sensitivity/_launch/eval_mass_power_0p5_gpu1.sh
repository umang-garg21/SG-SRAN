#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper
if [ "$(cat experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ESTATUS 2>/dev/null)" = EDONE ]; then
  echo "SKIP eval mass_power_0p5"
else
  echo "[$(date +%F_%T)] EVAL mass_power_0p5 gpu1"
  /data/home/umang/miniconda3/envs/material/bin/python analysis/evaluate_single_sgsran_summary.py --summary experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/inference/test_best/summary.json --label 'SG-SRAN mass-power 0.5' --task 'IN718 4x4 router mass-power 0.5' --symmetry O --device cuda:0 --composition-device cuda:0 --chunk-centers 8192 --out-json analysis/out/router_mass_power_sensitivity_20260723/metrics_mass_power_0p5.json --out-csv analysis/out/router_mass_power_sensitivity_20260723/metrics_mass_power_0p5.csv > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/logs/eval_test_best.log 2>&1 && echo EDONE > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ESTATUS || echo EFAILED > experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ESTATUS
fi
