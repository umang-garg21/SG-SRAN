# EBSDSR SG-SRAN BisQue handoff

This folder is the complete handoff for replacing the legacy BisQue image
`nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1` with the paper SG-SRAN models.
It contains the tested Docker image, reproducible source, both paper
checkpoints, the exact public BisQue Ti64 input and expected output, an FCC
fixture, checksums, and deployment/test scripts. No files from the original
research repository are required.

## What is included

- `docker-image/ebsdsr_sgsran-paper.tar.gz`: exact prebuilt image archive.
- `source/`: standalone Docker build context and BisQue module implementation.
- `source/bisque/EBSDSR.xml`: updated BisQue descriptor.
- `source/bisque/PythonScriptWrapper.py`: MEX entry wrapper.
- `checkpoints/fcc_epoch_0012.pt`: FCC/IN718 paper checkpoint.
- `checkpoints/hcp_best_model.pt`: HCP/Ti64 paper checkpoint.
- `fixtures/hcp_bisque_exact/`: exact public BisQue input, legacy result,
  SG-SRAN result, and comparison.
- `fixtures/fcc_in718/IN718_LR.npy`: genuine FCC smoke-test input.
- `scripts/`: verification, loading, building, testing, and registry scripts.
- `CHECKSUMS.sha256`: integrity hashes for every handoff file except itself.

## Image identity

The tested local image is:

```text
image: ebsdsr:sgsran-paper
candidate registry tag: nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.2-sgsran
image ID: sha256:e3514e1769d13336045fab82ff4d19a55ac764d442d1129a2773938f086625a5
base runtime: PyTorch 2.5.1, CUDA 12.4, cuDNN 9
```

The paper checkpoints are:

```text
FCC  e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352
HCP  20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0
```

## Developer quick start

From the root of this folder:

```bash
./scripts/verify_checksums.sh
./scripts/load_image.sh
./scripts/smoke_test.sh
```

`smoke_test.sh` runs both paper checkpoints and verifies shapes, material,
symmetry, checkpoint hashes, quaternion norms, and all expected artifacts. It
requires an NVIDIA-capable Docker runtime by default. A much slower CPU test is
available with `ALLOW_CPU=1 ./scripts/smoke_test.sh`.

If the image archive cannot be used, rebuild from the included source:

```bash
./scripts/build_image.sh
./scripts/smoke_test.sh
```

## BisQue production configuration

Configure the BisQue worker to use:

```text
image: nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.2-sgsran
workdir: /module
command: python3 PythonScriptWrapper.py --mex_url <mex-url> --bisque_token <token>
GPU: one NVIDIA GPU
```

Mount and configure:

```text
<this-folder>/checkpoints:/checkpoints:ro
<persistent-cache-directory>:/cache

SGSRAN_FCC_CHECKPOINT=/checkpoints/fcc_epoch_0012.pt
SGSRAN_HCP_CHECKPOINT=/checkpoints/hcp_best_model.pt
SGSRAN_DEFAULT_MATERIAL=HCP
SGSRAN_DEVICE=auto
SGSRAN_IPF_REF_DIR=Z
```

Register or update the module using `source/bisque/EBSDSR.xml`. The updated
descriptor preserves the legacy names `EBSDSR`, `Input Image`, `Output Arr`,
and `Input Output IPF`. It adds `Material Type`, individual input/output IPF
images, a result bundle, and metadata.

To publish the safe candidate tag:

```bash
./scripts/push_candidate.sh
```

The script deliberately refuses to overwrite `v0.0.1`. Keep the old tag
available until a live MEX run succeeds.

## Input and output contract

The input is a numerical quaternion map, not an RGB image:

- `.npy`: `(H, W, 4)` or `(4, H, W)`
- `.npz`: key `quaternions`, `lr_quaternions`, `input`, or `arr_0`
- dtype is converted to `float32`
- default channel order is scalar-first `(w, x, y, z)`
- scalar-last is supported by the standalone API/CLI
- dimensions may vary; practical size is limited by GPU memory and runtime

The BisQue module performs 4-by-4 spatial upsampling and publishes:

- `Output Arr`: super-resolved `(4H, 4W, 4)` quaternion `.npy`
- `Input Output IPF`: combined material-correct IPF visualization
- `Input IPF`: low-resolution IPF visualization and key
- `Output IPF`: super-resolved IPF visualization and key
- `Result Bundle`: `.npz` containing LR/SR maps and material information
- `Metadata`: JSON with shapes, symmetry, checkpoint hash, and versions

FCC uses cubic `Oh`; HCP uses hexagonal `D6h`.

## Required acceptance sequence

1. Verify checksums.
2. Load the archive or build the image.
3. Run both local smoke tests.
4. Push only `v0.0.2-sgsran`.
5. Register the updated XML in a staging BisQue module.
6. Run the exact Ti64 fixture as a live MEX and confirm all six outputs.
7. Run the FCC fixture as a live MEX and confirm `FCC`/`Oh` metadata.
8. Switch the production module to the candidate image.
9. Retain `v0.0.1` for rollback until production validation is complete.

## Rollback

Point the BisQue module back to:

```text
nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1
```

No data migration is required. The legacy input and the two legacy output
names were preserved.

## Operational notes

- Keep one worker per GPU. Inference is serialized inside each process.
- The first request for a material can be slower while decoder lookup data is
  initialized. Persist `/cache` between container runs.
- The image contains no credentials, BisQue token, or private registry login.
- PyTorch checkpoints should be treated as trusted executable model data; do
  not permit arbitrary untrusted checkpoint uploads.

