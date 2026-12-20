#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti64 nearest s43"
else
  echo "[$(date +%F_%T)] TRAIN Ti64 nearest s43 gpu6"
  bash experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43/run.sh 6 > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43/logs/train.log 2>&1 && echo DONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43/STATUS || echo FAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s43/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s46/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 bicubic s46"
else
  echo "[$(date +%F_%T)] TRAIN IN718 bicubic s46 gpu6"
  bash experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s46/run.sh 6 > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s46/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s46/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s46/STATUS
fi
