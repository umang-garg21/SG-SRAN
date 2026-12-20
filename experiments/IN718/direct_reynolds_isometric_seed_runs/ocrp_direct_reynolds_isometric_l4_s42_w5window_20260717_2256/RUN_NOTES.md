# IN718 SG-SRAN 5x5 support-window ablation

Controlled test requested to see whether the Ti64-style smaller local support window improves IN718.

Changed from the current IN718 seed-42 Reynolds/L4 model:
- `window_size`: 9 -> 5
- `cluster_window_size`: unset -> 5

Kept fixed: seed 42, dataset split, learning rate, feature-distance threshold, LR/HR refinement kernels, and direct-Reynolds isometric L4 representation.

Launch script: `/data/home/umang/Materials/Reynolds-QSR_paper/experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_w5window_20260717_2256/logs/launch_train_infer_eval.sh`
Metric outputs: `/data/home/umang/Materials/Reynolds-QSR_paper/analysis/out/in718_ocrp_w5window_ablation_20260717_2256`
