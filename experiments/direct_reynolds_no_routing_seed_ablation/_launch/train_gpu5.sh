#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti64 nearest s42"
else
  echo "[$(date +%F_%T)] TRAIN Ti64 nearest s42 gpu5"
  bash experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/run.sh 5 > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/logs/train.log 2>&1 && echo DONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/STATUS || echo FAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s42/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 bicubic s45"
else
  echo "[$(date +%F_%T)] TRAIN IN718 bicubic s45 gpu5"
  bash experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/run.sh 5 > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s45/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 nearest s46"
else
  echo "[$(date +%F_%T)] TRAIN IN718 nearest s46 gpu5"
  bash experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/run.sh 5 > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s46/STATUS
fi
