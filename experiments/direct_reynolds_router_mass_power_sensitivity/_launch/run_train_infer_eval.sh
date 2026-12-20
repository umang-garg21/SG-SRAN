#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
TRAIN_JOBS=(experiments/direct_reynolds_router_mass_power_sensitivity/_launch/train_mass_power_0p0_gpu0.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/train_mass_power_0p5_gpu1.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/train_mass_power_1p0_gpu2.sh)
INFER_JOBS=(experiments/direct_reynolds_router_mass_power_sensitivity/_launch/infer_mass_power_0p0_gpu0.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/infer_mass_power_0p5_gpu1.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/infer_mass_power_1p0_gpu2.sh)
EVAL_JOBS=(experiments/direct_reynolds_router_mass_power_sensitivity/_launch/eval_mass_power_0p0_gpu0.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/eval_mass_power_0p5_gpu1.sh experiments/direct_reynolds_router_mass_power_sensitivity/_launch/eval_mass_power_1p0_gpu2.sh)
TRAIN_STATUS=(experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p0_s42/STATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/STATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_1p0_s42/STATUS)
INFER_STATUS=(experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p0_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_1p0_s42/ISTATUS)
EVAL_STATUS=(experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p0_s42/ESTATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_0p5_s42/ESTATUS experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity/ocrp_direct_reynolds_isometric_l4_mass_power_1p0_s42/ESTATUS)

echo '[mass-power] training sensitivity runs'
pids=()
for job in "${TRAIN_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${TRAIN_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != DONE ]; then echo "[mass-power] failed train status: $st"; exit 1; fi
done

echo '[mass-power] running inference'
pids=()
for job in "${INFER_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${INFER_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != IDONE ]; then echo "[mass-power] failed infer status: $st"; exit 1; fi
done

echo '[mass-power] evaluating'
pids=()
for job in "${EVAL_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${EVAL_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != EDONE ]; then echo "[mass-power] failed eval status: $st"; exit 1; fi
done

echo '[mass-power] done'
