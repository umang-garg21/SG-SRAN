# SG-SRAN: compact, symmetry-aware EBSD super-resolution

**Recent project (2026).** SG-SRAN advances EBSD super-resolution by learning in a latent space that respects crystal symmetry. A frozen, locally isometric encoder maps symmetry-equivalent orientations to the same representation, while a feature-consistent local support prevents information from being mixed across grain boundaries. A dictionary-based decoder then returns valid crystal orientations. Across face-centered-cubic and hexagonal close-packed benchmarks, the method matches 15–16-million-parameter backbones with only 27–49 thousand trainable parameters, while achieving the lowest p68 errors and highest inverse-pole-figure fidelity in the reported comparisons and transferring to alloys not seen during training. The result is both scientifically grounded and lightweight enough for practical deployment. Its BisQue integration makes high-quality orientation reconstruction accessible through a browser and extends a collaboration spanning computer vision, materials characterization, mechanics, and scientific data infrastructure.

**Images:**

1. `figures/03_sgsran_pipeline.webp`
2. `figures/03_sgsran_all_methods_ti6al4v.png`

**Caption 1 — architecture:** The SG-SRAN project page's lead figure shows the full pipeline from invariant encoding through routed upsampling and dictionary decoding, together with the local feature-cluster and slot-proposal mechanism used to assign each high-resolution subpixel.

**Caption 2 — all-method comparison:** Ti-6Al-4V IPF-Z maps compare the low-resolution input, deterministic interpolation and learned baselines with SG-SRAN and the high-resolution target across four held-out tests. The common HCP color key and spatial extent make differences in grain interiors and boundaries directly visible.

**Links:** [Project page](https://umang-garg21.github.io/SG-SRAN/) · [Code repository](https://github.com/umang-garg21/SG-SRAN) · [arXiv preprint](https://arxiv.org/abs/2609.10898)

