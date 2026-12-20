# Ti64 DIC McLean phase-kernel pixel-shuffle offset-conv no-mask ablation

This run keeps the existing Train/Val/Test split and removes the center-conditioned TP(center, neighbor-summary) update from all feature convolutions. Each 3x3 offset instead has its own e3nn equivariant linear map, and the offset responses are summed like a conventional convolution.

Cosine neighbor gates are disabled for comparability with the previous no-mask run.

Launch script: `/data/home/umang/Materials/Reynolds-QSR_paper/experiments/Ti64_DIC_Mclean_fresh_4x4_existing_split/phase_kernel_pixelshuffle_l6_offsetconv_nomask_4x4_fresh_ti64_dic_mclean/logs/launch_train.sh`
GPU: `3`
