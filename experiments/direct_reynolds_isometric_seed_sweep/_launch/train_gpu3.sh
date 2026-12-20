#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train Ti_Al_1pct s46"
else
  echo "[$(date +%F_%T)] TRAIN Ti_Al_1pct s46 gpu3"
  bash experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/run.sh 3 > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/logs/train.log 2>&1 && echo DONE > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/STATUS || echo FAILED > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/STATUS
fi
