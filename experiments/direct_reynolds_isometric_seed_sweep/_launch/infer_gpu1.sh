#!/usr/bin/env bash
set -u
cd /data/home/umang/Materials/Reynolds-QSR_paper

if [ "$(cat experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/ISTATUS 2>/dev/null)" = IDONE ]; then
  echo "SKIP infer IN718 s43"
else
  echo "[$(date +%F_%T)] INFER IN718 s43 gpu1"
  /data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/inference/test_best --gpu_ids 1 --skip_ipf > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/logs/infer_test_best.log 2>&1 && echo IDONE > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/ISTATUS || echo IFAILED > experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/ISTATUS
fi

if [ "$(cat experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/ISTATUS 2>/dev/null)" = IDONE ]; then
  echo "SKIP infer Ti_Al_1pct s45"
else
  echo "[$(date +%F_%T)] INFER Ti_Al_1pct s45 gpu1"
  /data/home/umang/miniconda3/envs/material/bin/python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45 --config config_new.json --checkpoint best_model.pt --split Test --out_dir experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/inference/test_best --gpu_ids 1 --skip_ipf > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/logs/infer_test_best.log 2>&1 && echo IDONE > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/ISTATUS || echo IFAILED > experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/ISTATUS
fi
