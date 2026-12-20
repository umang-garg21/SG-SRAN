#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s43/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti64 bicubic s43"
else
  echo "[$(date +%F_%T)] TRAIN Ti64 bicubic s43 gpu1"
  bash experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s43/run.sh 1 > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s43/logs/train.log 2>&1 && echo DONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s43/STATUS || echo FAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s43/STATUS
fi

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s46/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti64 nearest s46"
else
  echo "[$(date +%F_%T)] TRAIN Ti64 nearest s46 gpu1"
  bash experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s46/run.sh 1 > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s46/logs/train.log 2>&1 && echo DONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s46/STATUS || echo FAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_nearest_s46/STATUS
fi
