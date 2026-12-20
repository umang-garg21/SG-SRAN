#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/home/umang/Materials/Reynolds-QSR_paper
PY=/data/home/umang/miniconda3/envs/material/bin/python
EXP="$ROOT/experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/edsr_x2_s42"
PAPER="$ROOT/Paper/202608_Umang_EBSD_SR_fwd/EBSD_SR_Nature_NMI"
GPU="${1:-7}"
STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP="$EXP/backups/reproduced_lr3e4_collapse_before_lr1e4_$STAMP"
STATUS="$EXP/RERUN_STATUS"
LAUNCH_LOG_DIR="$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/logs"

mkdir -p "$BACKUP" "$EXP/logs" "$EXP/checkpoints" "$EXP/inference/test_best" "$LAUNCH_LOG_DIR"

cp "$EXP/config.json" "$BACKUP/config_lr1e4.json"
for f in \
  "$EXP/checkpoints/best_model.pt" \
  "$EXP/checkpoints/last_checkpoint.pt" \
  "$EXP/checkpoints/history.json" \
  "$EXP/inference/test_best/summary.json" \
  "$EXP/logs/train_scaling_seed42.log" \
  "$EXP/logs/infer_test_best_scaling_seed42.log"; do
  if [ -f "$f" ]; then
    cp "$f" "$BACKUP/$(basename "$f")"
  fi
done

printf 'RERUNNING lr1e-4 train %s gpu=%s\n' "$(date)" "$GPU" > "$STATUS"
"$PY" "$ROOT/training/train_jangid_baseline.py" \
  --exp_dir "$EXP" \
  --config config.json \
  --gpu "$GPU" \
  --skip_viz \
  > "$EXP/logs/train_scaling_seed42.log" 2>&1

printf 'INFERENCE lr1e-4 %s gpu=%s\n' "$(date)" "$GPU" >> "$STATUS"
"$PY" "$ROOT/inference/infer_jangid_baseline.py" \
  --exp_dir "$EXP" \
  --config config.json \
  --checkpoint best_model.pt \
  --split Test \
  --out_dir "$EXP/inference/test_best" \
  --max_visualizations 0 \
  --gpu "$GPU" \
  > "$EXP/logs/infer_test_best_scaling_seed42.log" 2>&1

printf 'RENDER lr1e-4 %s\n' "$(date)" >> "$STATUS"
"$PY" "$ROOT/analysis/render_current_isotropic_scaling_panel.py" \
  > "$LAUNCH_LOG_DIR/render_current_isotropic_scaling_panel_after_ti_edsr_x2_lr1e4.log" 2>&1

printf 'COMPILE lr1e-4 %s\n' "$(date)" >> "$STATUS"
cd "$PAPER"
env PATH=/data/home/umang/.local/bin:$PATH pdflatex -interaction=nonstopmode -halt-on-error main.tex \
  > "$LAUNCH_LOG_DIR/compile_after_ti_edsr_x2_lr1e4_pass1.log" 2>&1
env PATH=/data/home/umang/.local/bin:$PATH pdflatex -interaction=nonstopmode -halt-on-error main.tex \
  > "$LAUNCH_LOG_DIR/compile_after_ti_edsr_x2_lr1e4_pass2.log" 2>&1

printf 'DONE lr1e-4 %s backup=%s\n' "$(date)" "$BACKUP" >> "$STATUS"
