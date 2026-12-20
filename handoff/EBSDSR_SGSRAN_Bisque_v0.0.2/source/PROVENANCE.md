# Paper runtime provenance

The deployment was extracted from the current paper repository without
including experiment outputs or training datasets.

## FCC

- Crystal/symmetry: `fcc` / `Oh`
- Harmonic order: `l=4`
- Runtime config: `configs/fcc_paper.json`
- Source config:
  `experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205/config_new.json`
- Source checkpoint:
  `experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205/checkpoints/epoch_0012.pt`
- Checkpoint SHA-256:
  `e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352`

## HCP

- Crystal/symmetry: `hcp` / `D6h`
- Harmonic order: `l=6`
- Runtime config: `configs/hcp_paper.json`
- Source config:
  `experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/config_new.json`
- Source checkpoint:
  `experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/checkpoints/best_model.pt`
- Checkpoint SHA-256:
  `20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0`

Both runtime configs retain the inference-relevant model and decoder settings
from their source experiments. Dataset/training paths were removed, and the
decoder table cache was relocated to the external `/cache` volume.

