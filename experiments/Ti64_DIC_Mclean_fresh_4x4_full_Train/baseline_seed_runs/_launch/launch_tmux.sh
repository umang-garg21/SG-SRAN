#!/usr/bin/env bash
set -euo pipefail
if ! tmux has-session -t ti64_base5_g0 2>/dev/null; then tmux new-session -d -s ti64_base5_g0 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu0.sh; fi
if ! tmux has-session -t ti64_base5_g1 2>/dev/null; then tmux new-session -d -s ti64_base5_g1 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu1.sh; fi
if ! tmux has-session -t ti64_base5_g2 2>/dev/null; then tmux new-session -d -s ti64_base5_g2 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu2.sh; fi
if ! tmux has-session -t ti64_base5_g3 2>/dev/null; then tmux new-session -d -s ti64_base5_g3 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu3.sh; fi
if ! tmux has-session -t ti64_base5_g4 2>/dev/null; then tmux new-session -d -s ti64_base5_g4 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu4.sh; fi
if ! tmux has-session -t ti64_base5_g5 2>/dev/null; then tmux new-session -d -s ti64_base5_g5 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu5.sh; fi
if ! tmux has-session -t ti64_base5_g6 2>/dev/null; then tmux new-session -d -s ti64_base5_g6 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs/_launch/worker_gpu6.sh; fi
