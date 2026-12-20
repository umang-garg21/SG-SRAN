# Ti64 DIC McLean OCRP w5-local rerun

This run keeps the existing dataset split and reruns OCRP with smaller local support.

Key changes from the completed OCRP Ti64 run:
- `window_size`: 9 -> 5
- `cluster_window_size`: explicit 5
- `lr_conv1_kernel_size`: 5 -> 3
- `cluster_threshold_deg`: 2 -> 5
- `cluster_feature_l2_threshold`: 2 degree equivalent -> 5 degree equivalent
- HR refinement: one 3x3 residual pass at weight 0.2; second HR pass disabled

Launch script: `/data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_existing_split/ocrp_direct_reynolds_isometric_l6_w5local_4x4_fresh_ti64_dic_mclean/logs/launch_train.sh`
GPU: `0`
