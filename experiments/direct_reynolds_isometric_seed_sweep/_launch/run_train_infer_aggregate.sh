#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
TRAIN_JOBS=(experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu0.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu1.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu2.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu3.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu4.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu5.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/train_gpu6.sh)
INFER_JOBS=(experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu0.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu1.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu2.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu3.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu4.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu5.sh experiments/direct_reynolds_isometric_seed_sweep/_launch/infer_gpu6.sh)
TRAIN_STATUS=(experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42/STATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/STATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/STATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s45/STATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/STATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s42/STATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s43/STATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s44/STATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/STATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/STATUS)
INFER_STATUS=(experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s43/ISTATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s44/ISTATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s45/ISTATUS experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s46/ISTATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s42/ISTATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s43/ISTATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s44/ISTATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s45/ISTATUS experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s46/ISTATUS)

echo '[master] training missing seeds'
pids=()
for job in "${TRAIN_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${TRAIN_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != DONE ]; then echo "[master] failed train status: $st"; exit 1; fi
done

echo '[master] running test inference from best checkpoints'
pids=()
for job in "${INFER_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${INFER_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != IDONE ]; then echo "[master] failed infer status: $st"; exit 1; fi
done

echo '[master] aggregating metrics'
/data/home/umang/miniconda3/envs/material/bin/python analysis/evaluate_direct_reynolds_isometric_seed_sweep.py
echo '[master] done'
