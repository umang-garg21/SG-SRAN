#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s44/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti64 bicubic s44"
else
  echo "[$(date +%F_%T)] TRAIN Ti64 bicubic s44 gpu2"
  bash experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s44/run.sh 2 > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s44/logs/train.log 2>&1 && echo DONE > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s44/STATUS || echo FAILED > experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_no_routing_bicubic_s44/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 bicubic s42"
else
  echo "[$(date +%F_%T)] TRAIN IN718 bicubic s42 gpu2"
  bash experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/run.sh 2 > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s43/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 nearest s43"
else
  echo "[$(date +%F_%T)] TRAIN IN718 nearest s43 gpu2"
  bash experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s43/run.sh 2 > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s43/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s43/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs/ocrp_direct_reynolds_isometric_l4_no_routing_nearest_s43/STATUS
fi
