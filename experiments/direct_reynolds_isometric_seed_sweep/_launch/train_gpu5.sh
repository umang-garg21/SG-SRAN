#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 s44"
else
  echo "[$(date +%F_%T)] TRAIN IN718 s44 gpu5"
  bash experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/run.sh 5 > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/STATUS
fi
