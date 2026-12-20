#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 s43"
else
  echo "[$(date +%F_%T)] TRAIN IN718 s43 gpu4"
  bash experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/run.sh 4 > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/STATUS
fi

if [ "$(cat experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train IN718 s46"
else
  echo "[$(date +%F_%T)] TRAIN IN718 s46 gpu4"
  bash experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/run.sh 4 > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/STATUS
fi
