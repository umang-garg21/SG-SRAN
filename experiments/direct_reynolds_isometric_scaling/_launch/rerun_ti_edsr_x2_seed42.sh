#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PY="/data/home/umang/miniconda3/envs/material/bin/python"
EXP="$ROOT/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42"
PAPER="$ROOT/Paper/202608_Umang_EBSD_SR_fwd/EBSD_SR_Nature_NMI"
GPU="${1:-7}"
STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP="$EXP/backups/bad_edsr_x2_before_rerun_$STAMP"

mkdir -p "$EXP/logs" "$BACKUP"

trap 'echo "FAILED $(date)" > "$EXP/RERUN_STATUS"' ERR

echo "RERUNNING train $(date) gpu=$GPU" > "$EXP/RERUN_STATUS"

cp -a "$EXP/config.json" "$BACKUP/config.json"
if [ -f "$EXP/checkpoints/best_model.pt" ]; then
  cp -a "$EXP/checkpoints/best_model.pt" "$BACKUP/best_model.pt"
fi
if [ -f "$EXP/checkpoints/history.json" ]; then
  cp -a "$EXP/checkpoints/history.json" "$BACKUP/history.json"
fi
if [ -f "$EXP/inference/test_best/summary.json" ]; then
  cp -a "$EXP/inference/test_best/summary.json" "$BACKUP/summary.json"
fi
if [ -f "$EXP/logs/train_scaling_seed42.log" ]; then
  cp -a "$EXP/logs/train_scaling_seed42.log" "$BACKUP/train_scaling_seed42.log"
fi
if [ -f "$EXP/logs/infer_test_best_scaling_seed42.log" ]; then
  cp -a "$EXP/logs/infer_test_best_scaling_seed42.log" "$BACKUP/infer_test_best_scaling_seed42.log"
fi

"$PY" "$ROOT/training/train_jangid_baseline.py" \
  --exp_dir "$EXP" \
  --config config.json \
  --gpu "$GPU" \
  --skip_viz \
  > "$EXP/logs/train_scaling_seed42.log" 2>&1

echo "RERUNNING inference $(date) gpu=$GPU" > "$EXP/RERUN_STATUS"

"$PY" "$ROOT/inference/infer_jangid_baseline.py" \
  --exp_dir "$EXP" \
  --config config.json \
  --checkpoint best_model.pt \
  --split Test \
  --out_dir "$EXP/inference/test_best" \
  --max_visualizations 0 \
  --gpu "$GPU" \
  > "$EXP/logs/infer_test_best_scaling_seed42.log" 2>&1

echo "RERUNNING render $(date)" > "$EXP/RERUN_STATUS"

"$PY" "$ROOT/analysis/render_current_isotropic_scaling_panel.py" \
  > "$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/logs/render_current_isotropic_scaling_panel_after_ti_edsr_x2_rerun.log" 2>&1

echo "RERUNNING compile pass1 $(date)" > "$EXP/RERUN_STATUS"

(
  cd "$PAPER"
  env PATH="/data/home/umang/.local/bin:$PATH" pdflatex -interaction=nonstopmode -halt-on-error main.tex
) > "$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/logs/compile_after_ti_edsr_x2_rerun_pass1.log" 2>&1

echo "RERUNNING compile pass2 $(date)" > "$EXP/RERUN_STATUS"

(
  cd "$PAPER"
  env PATH="/data/home/umang/.local/bin:$PATH" pdflatex -interaction=nonstopmode -halt-on-error main.tex
) > "$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/logs/compile_after_ti_edsr_x2_rerun_pass2.log" 2>&1

echo "DONE $(date) backup=$BACKUP" > "$EXP/RERUN_STATUS"
