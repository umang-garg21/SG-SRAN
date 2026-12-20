#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/ESTATUS 2>/dev/null)" = EDONE ]; then
  echo "SKIP eval Ti64 nearest s42"
else
  echo "[$(date +%F_%T)] EVAL Ti64 nearest s42 gpu5"
  /data/home/umang/miniconda3/envs/material/bin/python analysis/evaluate_single_sgsran_summary.py --summary experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/inference/test_best/summary.json --label 'SG-SRAN no-routing nearest' --task 'Ti-6Al-4V 4x4 no-routing nearest' --symmetry D6 --device cuda:0 --composition-device cuda:0 --chunk-centers 8192 --out-json analysis/out/no_routing_seed_ablation_20260723/Ti64_nearest_s42.json --out-csv analysis/out/no_routing_seed_ablation_20260723/Ti64_nearest_s42.csv > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/logs/eval_test_best.log 2>&1 && echo EDONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/ESTATUS || echo EFAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/ESTATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/ESTATUS 2>/dev/null)" = EDONE ]; then
  echo "SKIP eval IN718 bicubic s45"
else
  echo "[$(date +%F_%T)] EVAL IN718 bicubic s45 gpu5"
  /data/home/umang/miniconda3/envs/material/bin/python analysis/evaluate_single_sgsran_summary.py --summary experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/inference/test_best/summary.json --label 'SG-SRAN no-routing bicubic' --task 'IN718 4x4 no-routing bicubic' --symmetry O --device cuda:0 --composition-device cuda:0 --chunk-centers 8192 --out-json analysis/out/no_routing_seed_ablation_20260723/IN718_bicubic_s45.json --out-csv analysis/out/no_routing_seed_ablation_20260723/IN718_bicubic_s45.csv > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/logs/eval_test_best.log 2>&1 && echo EDONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/ESTATUS || echo EFAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/ESTATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/ESTATUS 2>/dev/null)" = EDONE ]; then
  echo "SKIP eval IN718 nearest s46"
else
  echo "[$(date +%F_%T)] EVAL IN718 nearest s46 gpu5"
  /data/home/umang/miniconda3/envs/material/bin/python analysis/evaluate_single_sgsran_summary.py --summary experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/inference/test_best/summary.json --label 'SG-SRAN no-routing nearest' --task 'IN718 4x4 no-routing nearest' --symmetry O --device cuda:0 --composition-device cuda:0 --chunk-centers 8192 --out-json analysis/out/no_routing_seed_ablation_20260723/IN718_nearest_s46.json --out-csv analysis/out/no_routing_seed_ablation_20260723/IN718_nearest_s46.csv > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/logs/eval_test_best.log 2>&1 && echo EDONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/ESTATUS || echo EFAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/ESTATUS
fi
