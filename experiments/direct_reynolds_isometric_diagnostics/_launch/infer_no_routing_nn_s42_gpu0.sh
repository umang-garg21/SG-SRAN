#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper
ISTATUS="$(cat experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/ISTATUS 2>/dev/null || true)"
if [ "$ISTATUS" = IDONE ] || [ "$ISTATUS" = IRUNNING ]; then
  echo "SKIP infer no_routing_nn_s42"
else
  echo "[$(date +%F_%T)] INFER no_routing_nn_s42 gpu0"
  /data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/inference/test_best --gpu_ids 0 --skip_ipf > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/logs/infer_test_best.log 2>&1 && echo IDONE > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/ISTATUS || echo IFAILED > experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/ISTATUS
fi
