# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Quaternion-valued super-resolution of crystalline orientation (EBSD) fields. The
headline method is **OCRP (Orientation-Cluster Routed Patches)**: it encodes
low-resolution quaternion maps into symmetry-aware equivariant features, routes
high-resolution patch tokens through clustered orientation "slots", refines with
masked equivariant convs, and decodes back to quaternions via cubochoric
sampling. The work targets symmetry-boundary crossings, grain-boundary
discontinuities, and interpretability of learned SR. `Q-RBSA/` is the prior-work
baseline (a vendored research repo with its own entrypoints).

The README is accurate and detailed — read it for the canonical train/infer/probe
command recipes. This file covers the architecture and gotchas not obvious from
the README.

## Setup gotchas

- `requirements.txt` is **incomplete**: the core models import `e3nn` and `orix`
  (used in `models/SR_ocrp.py`, `utils/symmetry_utils.py`), but neither is
  listed. Install them separately before training/inference will run.
- Datasets live **outside the repo** at absolute paths baked into each
  experiment config's `dataset_root` (e.g.
  `/data/home/umang/Materials/Materials_data_mount/datasets/IN718_QSR_x4`). They
  are produced by an external `build_quaternion_sr_dataset` and described by a
  `dataset_info.json` in the dataset folder. Expect `*.npy` data and most
  `experiments/**/runs|logs|checkpoints` to be gitignored.

## Running

All entrypoints are run as modules from repo root and take `--exp_dir` (pointing
at an `experiments/<material>/<run>/` folder) plus a `--config` *filename*
resolved relative to that dir:

```bash
python -m training.train_iso_embedding_ocrp --exp_dir experiments/IN718/iso_embedding_4x4_ocrp_01 --config config_new.json --gpu_ids 0
pytest                      # scoped to tests/, ignores archive/ (see pytest.ini)
pytest tests/test_sr_ocrp_model.py::<name>   # single test
```

Conventions across configs: `config_new.json` = full run, `config_smoke.json` =
fast smoke run (small `smoke_take_first`), `config.json` = Q-RBSA-style runs.

## Architecture

**Model is selected dynamically from the config, not hardcoded.** The shared
trainer reads `model.model_module` / `model.model_class` from the config and does
`getattr(importlib.import_module(model_module), model_class)`
(`training/train_iso_embedding_sr_attn.py:1674-1677`). So `models/` holds many
interchangeable SR variants (`SR_ocrp.py`, `SR_ocrp_anchorless.py`,
`SR_4x4_from_4x1_ocrp_anchorless.py`, `SR_4x4_no_routing.py`, naive-router
ablations, etc.) and which one runs is purely a config choice. To trace a run,
read its config's model fields first.

**Single shared trainer.** `training/train_iso_embedding_ocrp.py` is a thin
shim that sets `CUDA_VISIBLE_DEVICES` from `--gpu_ids` *before* importing torch,
then delegates to `main()` in `training/train_iso_embedding_sr_attn.py`. That
file is the real, large training loop used by all the `iso_embedding_*` models.

**Symmetry handling is central.** Crystal symmetry groups drive both the
equivariant feature space and the loss. `utils/symmetry_utils.py` canonicalizes
symmetry names (aliases like `fcc`/`cubic`/`m-3m` → `Oh`, `hcp`/`hex` → `D6h`)
and resolves them to `orix` symmetry objects. Precomputed group operators live in
`symmetry_groups/*.npy` (`O`, `Oh`, `D6h` and their inverses). Configs carry
`symmetry_group` + `crystal`; `training/config_utils.py:harmonize_symmetry_and_crystal`
reconciles them against the dataset's recorded symmetry. Quaternion math is in
`utils/quat_ops.py`.

**Data path.** `training/quaternion_dataset.py` (`QuaternionDataset`) loads
LR/HR `.npy` pairs named `<ds>_<split>_<hr|lr>_<axis>_block_<id>.npy`, with
optional in-RAM preloading. `training/data_loading.py:build_dataloader` wraps it.

**Inference + analysis.** `inference/infer_iso_embedding_sr_attn.py` writes
`sr_quaternions/*.npy`, IPF `*.png`, and `summary.json` under
`experiments/.../inference/<split>/`. `analysis/probe_ocrp_stages.py` and
`probe_ocrp_macro_stages.py` dump per-stage OCRP routing/slot signals for a
single sample (interpretability). IPF rendering is in `visualization/ipf_render.py`
(Python) and `visualization/ebsd_ipf.m` (MATLAB).

**`boundary_prep/`** holds grain-boundary segmentation and SLERP-based
boundary-aware interpolation used by the `*_boundary_aware` inference path.

## Directory map

- `models/` — interchangeable SR model variants + `local_iso_embedding.py`
  (equivariant embedding builders), selected via config.
- `training/` — shared trainer, dataset, config harmonization, `run_*.sh` launchers.
- `inference/` — inference entrypoints + shell launchers.
- `analysis/` — OCRP stage probes, comparison notebooks, tables.
- `experiments/<material>/<run>/` — per-run `config_*.json`; materials include
  IN718 (fcc/Oh), Ti_Al_1pct & Ti7/CoNi zero-shot (hcp/D6h); includes ablations
  (`*_abl_*`, `*_no_routing_*`).
- `Q-RBSA/` — vendored baseline with its own README/entrypoints; not part of the
  OCRP package.
- `archive/`, `debugging/`, `ideas/`, `eqv_inv_tests/`, `symmetry_tests/` —
  legacy/exploratory; excluded from the test suite.

## Paper edits

When editing anything under `Paper/EBSD_SR_Nature_v3/`, follow the
paper-writing contract in `Paper/EBSD_SR_Nature_v3/CLAUDE.md` (persona,
grounded claims, red track-changes, BSM coverage, NMI conventions, etc.).
