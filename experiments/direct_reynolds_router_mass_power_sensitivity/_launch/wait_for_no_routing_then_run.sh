#!/usr/bin/env bash
set -euo pipefail
cd /data/home/umang/Materials/Reynolds-QSR_paper
while tmux has-session -t no_routing_ablation_20260723 2>/dev/null; do
  echo "[$(date +%F_%T)] waiting for no_routing_ablation_20260723"
  sleep 300
done
bash experiments/direct_reynolds_router_mass_power_sensitivity/_launch/run_train_infer_eval.sh
