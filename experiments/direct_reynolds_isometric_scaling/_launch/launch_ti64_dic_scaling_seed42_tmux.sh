#!/usr/bin/env bash
set -euo pipefail
if ! tmux has-session -t ti64_scale42_g0 2>/dev/null; then tmux new-session -d -s ti64_scale42_g0 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu0.sh; fi
if ! tmux has-session -t ti64_scale42_g1 2>/dev/null; then tmux new-session -d -s ti64_scale42_g1 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu1.sh; fi
if ! tmux has-session -t ti64_scale42_g2 2>/dev/null; then tmux new-session -d -s ti64_scale42_g2 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu2.sh; fi
if ! tmux has-session -t ti64_scale42_g3 2>/dev/null; then tmux new-session -d -s ti64_scale42_g3 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu3.sh; fi
if ! tmux has-session -t ti64_scale42_g4 2>/dev/null; then tmux new-session -d -s ti64_scale42_g4 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu4.sh; fi
if ! tmux has-session -t ti64_scale42_g5 2>/dev/null; then tmux new-session -d -s ti64_scale42_g5 /data/home/umang/Materials/Reynolds-QSR_paper/experiments/direct_reynolds_isometric_scaling/_launch/ti64_dic_scaling_seed42_gpu5.sh; fi
