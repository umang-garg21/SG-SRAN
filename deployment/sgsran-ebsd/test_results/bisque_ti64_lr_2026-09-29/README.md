# BisQue Ti64 legacy vs SG-SRAN comparison

Test date: 2026-09-29

## Resources

- Public input resource:
  `https://bisque2.ece.ucsb.edu/data_service/00-hKagzXUKQB2Nvv8eFr2koQ`
- Input file: `Ti64_LR.npy`
- Input SHA-256:
  `1da215c9e6698eb295a99056c432ac8d2afed500aea45a3056da08a997ebe998`
- Referenced legacy execution output (private/login required):
  `https://bisque2.ece.ucsb.edu/data_service/00-AHySDxNNhCKJrxFEPmPwQ5`

## Runs

The legacy image
`nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1` and the replacement image
`ebsdsr:sgsran-paper` were both run locally on the exact downloaded input.

- Input: `34 x 112 x 4`, HCP scalar-first unit quaternions
- Legacy output: `136 x 448 x 4`
- SG-SRAN output: `136 x 448 x 4`
- Scale: `4 x 4`
- New checkpoint SHA-256:
  `20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0`

The replacement emits the legacy-compatible files `Ti64_SR.npy`,
`Ti64_LR_SR.png`, `Ti64_LR.png`, and `Ti64_SR.png`, plus
`ebsd_super_resolution.npz` and `metadata.json`.

## Prediction difference

The HCP-symmetry-aware per-pixel misorientation between the two predictions is:

- median: `0.2952 degrees`
- p68: `0.8929 degrees`
- mean: `7.6978 degrees`
- p90: `30.5782 degrees`
- p95: `58.0331 degrees`

These values compare the predictions to each other. They do not establish
which prediction is more accurate because this BisQue resource does not
provide a registered high-resolution ground truth.

See `comparison/comparison_metrics.json`, `comparison/legacy_vs_sgsran_ipf.png`,
and `comparison/legacy_vs_sgsran_misorientation.png`.

