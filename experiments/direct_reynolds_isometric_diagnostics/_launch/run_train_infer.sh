#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
TRAIN_JOBS=(experiments/direct_reynolds_isometric_diagnostics/_launch/train_no_routing_bicubic_s42_gpu0.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_no_routing_nn_s42_gpu1.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_no_residual_all_s42_gpu2.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_hr_residual_w0p0_s42_gpu3.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_hr_residual_w0p1_s42_gpu4.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_hr_residual_w0p5_s42_gpu5.sh experiments/direct_reynolds_isometric_diagnostics/_launch/train_hr_residual_w1p0_s42_gpu6.sh)
INFER_JOBS=(experiments/direct_reynolds_isometric_diagnostics/_launch/infer_no_routing_bicubic_s42_gpu0.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_no_routing_nn_s42_gpu1.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_no_residual_all_s42_gpu2.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_hr_residual_w0p0_s42_gpu3.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_hr_residual_w0p1_s42_gpu4.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_hr_residual_w0p5_s42_gpu5.sh experiments/direct_reynolds_isometric_diagnostics/_launch/infer_hr_residual_w1p0_s42_gpu6.sh)
TRAIN_STATUS=(experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_residual_all_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p0_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p1_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p5_s42/STATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/STATUS)
INFER_STATUS=(experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_bicubic_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_routing_nn_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_no_residual_all_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p0_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p1_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w0p5_s42/ISTATUS experiments/IN718/direct_reynolds_isometric_diagnostics/ocrp_direct_reynolds_isometric_l4_hr_residual_w1p0_s42/ISTATUS)

echo '[diagnostics] training direct-Reynolds diagnostic reruns'
pids=()
for job in "${TRAIN_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${TRAIN_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != DONE ]; then echo "[diagnostics] failed train status: $st"; exit 1; fi
done

echo '[diagnostics] running test inference from best checkpoints'
pids=()
for job in "${INFER_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
for st in "${INFER_STATUS[@]}"; do
  if [ "$(cat "$st" 2>/dev/null)" != IDONE ]; then echo "[diagnostics] failed infer status: $st"; exit 1; fi
done

echo '[diagnostics] done'
