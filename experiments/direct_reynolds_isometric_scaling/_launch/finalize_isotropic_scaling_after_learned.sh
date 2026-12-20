#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
PYTHON="/data/home/umang/miniconda3/envs/material/bin/python"
PAPER_DIR="$ROOT/Paper/202607_Umang_EBSD_SR_paper__NMI/EBSD_SR_Nature_v4"
LOG_DIR="$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/logs"
MASTER="$ROOT/experiments/direct_reynolds_isometric_scaling/_launch/run_learned_scaling_seed42_train_infer.sh"
LEARNED_SESSION="qsr_learned_scaling_seed42"
POLL_SECONDS="${POLL_SECONDS:-90}"
mkdir -p "$LOG_DIR"

check_scaling_complete() {
  "$PYTHON" - <<'PY'
from pathlib import Path

root = Path("/data/home/umang/Materials/Reynolds-QSR_paper")
missing: list[str] = []

materials = ("IN718", "Ti_Al_1pct")
learned = ("atindama", "qrbsa", "qedsr", "edsr", "rcan", "san", "han")
scales = ("2", "8")

for material in materials:
    for scale in scales:
        for slug in learned:
            path = (
                root
                / "experiments/direct_reynolds_isometric_scaling"
                / material
                / f"{slug}_x{scale}_s42/inference/test_best/summary.json"
            )
            if not path.exists():
                missing.append(str(path.relative_to(root)))

ocrp_required = [
    root / "experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x2_s42/inference/test_best/summary.json",
    root / "experiments/direct_reynolds_isometric_scaling/IN718/ocrp_direct_reynolds_isometric_l4_x8_s42/inference/test_best/summary.json",
    root / "experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x2_s42/inference/test_best/summary.json",
    root / "experiments/direct_reynolds_isometric_scaling/Ti_Al_1pct/ocrp_direct_reynolds_isometric_l6_x8_s42/inference/test_best/summary.json",
    root / "experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/summary.json",
    root / "experiments/Ti_Al_1pct/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l6_s42/inference/test_best/summary.json",
]
for path in ocrp_required:
    if not path.exists():
        missing.append(str(path.relative_to(root)))

if missing:
    print(f"missing {len(missing)} summaries")
    for item in missing[:12]:
        print(item)
    raise SystemExit(1)

print("all fig10 scaling summaries present")
PY
}

cd "$ROOT"

while true; do
  if check_scaling_complete; then
    date '+%Y-%m-%d %H:%M:%S %Z all summaries present; launching evaluation'
    break
  fi

  if tmux has-session -t "$LEARNED_SESSION" 2>/dev/null; then
    date "+%Y-%m-%d %H:%M:%S %Z waiting for $LEARNED_SESSION"
  else
    stamp="$(date +%Y%m%d_%H%M%S)"
    date "+%Y-%m-%d %H:%M:%S %Z restarting $LEARNED_SESSION for incomplete fig10 runs"
    tmux new-session -d -s "$LEARNED_SESSION" \
      "cd '$ROOT' && bash '$MASTER' > '$LOG_DIR/run_learned_scaling_seed42_${stamp}.log' 2>&1"
  fi
  sleep "$POLL_SECONDS"
done

date '+%Y-%m-%d %H:%M:%S %Z rendering corrected isotropic scaling panel'
QSR_SCALING_WORKERS=6 "$PYTHON" analysis/render_current_isotropic_scaling_panel.py \
  > "$LOG_DIR/render_current_isotropic_scaling_panel.log" 2>&1

date '+%Y-%m-%d %H:%M:%S %Z compiling manuscript'
cd "$PAPER_DIR"
env PATH=/data/home/umang/.local/bin:$PATH pdflatex -interaction=nonstopmode -halt-on-error main.tex \
  > "$LOG_DIR/finalize_compile_pass1.log" 2>&1
env PATH=/data/home/umang/.local/bin:$PATH pdflatex -interaction=nonstopmode -halt-on-error main.tex \
  > "$LOG_DIR/finalize_compile_pass2.log" 2>&1

date '+%Y-%m-%d %H:%M:%S %Z isotropic scaling finalization complete'
