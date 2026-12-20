# BisQue admin deployment

## 1. Verify and load

```bash
./scripts/verify_checksums.sh
./scripts/load_image.sh
```

If policy requires a local rebuild, use `./scripts/build_image.sh` instead.
Set `DOCKER_BUILD_NETWORK=host` if the worker has no Docker bridge.

## 2. Publish the candidate

```bash
./scripts/push_candidate.sh
```

This publishes only the default candidate
`nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume`. The script refuses the
legacy, previous, and `latest` tags unless the script itself is deliberately
changed. It never pushes during the local smoke test.

## 3. Worker configuration

```text
image: nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume
workdir: /module
command: python3 PythonScriptWrapper.py --mex_url <mex-url> --bisque_token <token>
GPU: one NVIDIA GPU per worker process
```

Mount:

```text
<handoff>/checkpoints:/checkpoints:ro
<persistent-cache>:/cache
```

Seed a fresh persistent cache by copying the contents of `decoder-cache/` into
`<persistent-cache>/decoder_lookup_tables/`. This is optional; missing tables
are generated automatically during the first FCC/HCP request.

Environment:

```text
SGSRAN_FCC_CHECKPOINT=/checkpoints/fcc_epoch_0012.pt
SGSRAN_HCP_CHECKPOINT=/checkpoints/hcp_best_model.pt
SGSRAN_DEFAULT_MATERIAL=HCP
SGSRAN_DEVICE=auto
SGSRAN_IPF_REF_DIR=Z
SGSRAN_MAX_OUTPUT_BYTES=8589934592
SGSRAN_MAX_PLANE_PIXELS=16777216
SGSRAN_MAX_PREVIEW_SLICES=64
SGSRAN_PREVIEW_TILE_EDGE=192
```

The output and per-plane limits are intentional safeguards. Raise them only
after checking worker RAM, free disk, GPU memory, and BisQue job timeout.

## 4. Register the descriptor

Register `source/bisque/EBSDSR.xml`. It preserves:

```text
module: EBSDSR
resource input: Input Image
legacy outputs: Output Arr, Input Output IPF
```

It adds dropdowns for:

```text
Material Type: FCC | HCP
Input Mode: IMAGE | BATCH | VOLUME
Upsampling Plane: XY | XZ | YZ
```

IMAGE and BATCH require XY. VOLUME requires the user to select the plane to be
super-resolved. The other volume axis is treated as the slice/batch axis and
is preserved exactly.

## 5. Acceptance sequence

1. Run `./scripts/smoke_test.sh` on the target worker.
2. Register the descriptor in a staging BisQue module.
3. Run the included HCP IMAGE fixture as a live MEX.
4. Run the HCP VOLUME fixture once for XY, XZ, and YZ.
5. Run the FCC BATCH fixture.
6. Confirm that all six outputs upload and the metadata shapes match the table
   in `README_FIRST.md`.
7. Confirm that the IPF images display the HCP or FCC key selected by material.
8. Switch the production EBSDSR module to the candidate image.
9. Retain `nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1` for rollback.

## 6. Rollback

Point the module back to:

```text
nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1
```

No data migration is required; legacy input and output names are preserved.

## Operational notes

- Do not accept arbitrary uploaded checkpoint files. PyTorch checkpoints must
  come from a trusted administrator-controlled path.
- Keep one service worker per GPU. Model and optimizing-decoder execution are
  serialized within the process.
- Slice depth primarily increases runtime and output-disk usage; in-plane size
  controls peak GPU memory.
- Preview montages are bounded to 64 sampled slices by default; NPY/NPZ arrays
  always contain the full result.
- The container contains no BisQue credentials or registry credentials.

