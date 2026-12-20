#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper
if [ "$(cat experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS 2>/dev/null)" = DONE ]; then
  echo "SKIP train no_routing_bicubic_s42"
else
  echo "[$(date +%F_%T)] TRAIN no_routing_bicubic_s42 gpu0"
  bash experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/run.sh 0 > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/logs/train.log 2>&1 && echo DONE > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS || echo FAILED > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS
fi
