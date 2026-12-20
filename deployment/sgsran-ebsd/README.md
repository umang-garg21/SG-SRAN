# SG-SRAN EBSD deployment

This directory is a standalone inference clone of the paper code. It packages
the exact FCC and HCP SG-SRAN/OCRP model definitions and inference settings,
while keeping checkpoints, datasets, and decoder lookup caches outside the
Docker image.

The service performs **4 x 4 spatial upsampling** and returns:

- `input_lr_quaternions.npy` — normalized low-resolution quaternion map
- `output_sr_quaternions.npy` — super-resolved quaternion map
- `ebsd_super_resolution.npz` — LR and SR maps plus material metadata
- `input_lr_ipf.png` — low-resolution IPF visualization and correct key
- `output_sr_ipf.png` — high-resolution IPF visualization and correct key
- `comparison_ipf.png` — input/output comparison and correct key
- `metadata.json` — shapes, symmetry, checkpoint SHA-256, and runtime versions

FCC uses the cubic `Oh` key; HCP uses the hexagonal `D6h` key.

## Input contract

The model input is a **numerical EBSD quaternion orientation map**, not an RGB
PNG/JPEG. Color-rendered IPF images have lost orientation information and
cannot be used to reconstruct a quantitative EBSD map.

Accepted files are `.npy` or `.npz` (key `quaternions`,
`lr_quaternions`, `input`, or `arr_0`). The input layout is explicit:

- `IMAGE`: `(H,W,4)` or channel-first `(4,H,W)`
- `BATCH`: `(N,H,W,4)` or channel-first `(N,4,H,W)`
- `VOLUME`: `(X,Y,Z,4)` or channel-first `(4,X,Y,Z)`

Rank-4 arrays require `BATCH` or `VOLUME`; they are deliberately not
guessed because both layouts have the same rank. Batch entries are independent
2D maps and use the `XY` setting. A volume accepts an explicit plane:

| Plane | Slices processed | Input | Output |
|---|---|---|---|
| `XY` | one per Z | `(X,Y,Z,4)` | `(4X,4Y,Z,4)` |
| `XZ` | one per Y | `(X,Y,Z,4)` | `(4X,Y,4Z,4)` |
| `YZ` | one per X | `(X,Y,Z,4)` | `(X,4Y,4Z,4)` |

Inference is sequential by slice and the output `.npy` is disk-backed, so
volume depth does not multiply GPU memory use. The legacy PNG outputs become
bounded slice montages for batches and volumes; the complete numerical result
remains in `output_sr_quaternions.npy` and `ebsd_super_resolution.npz`.

Quaternions default to scalar-first `(w, x, y, z)`. Scalar-last
`(x, y, z, w)` is supported with `quaternion_order=xyzw`. Inputs are checked
for finite, nonzero quaternions and normalized before inference.

## Paper checkpoints

Copy or mount the checkpoints from outside the image. In this source tree, the
paper checkpoints are:

```text
FCC: experiments/IN718/direct_reynolds_isometric_seed_runs/
     ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205/
     checkpoints/epoch_0012.pt

HCP: experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/
     ocrp_direct_reynolds_isometric_l6_w5local_s42/checkpoints/best_model.pt
```

From this directory, prepare the Compose layout with:

```bash
mkdir -p checkpoints data output cache
cp ../../experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205/checkpoints/epoch_0012.pt checkpoints/fcc_epoch_0012.pt
cp ../../experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/checkpoints/best_model.pt checkpoints/hcp_best_model.pt
```

Only load checkpoints from a trusted source. PyTorch checkpoint files are a
model serialization format, not a safe general-purpose upload format.

## Build and serve

An NVIDIA driver, NVIDIA Container Toolkit, and a Docker installation with GPU
support are recommended.

```bash
docker compose build
docker compose up -d
curl http://localhost:8000/healthz
```

The first request for each crystal/configuration can be slower because the
decoder lookup table is initialized. The named `/cache` volume keeps this table
across container restarts.

Submit a request using the checkpoint configured for its material:

```bash
curl -f -X POST http://localhost:8000/v1/super-resolve \
  -F material=FCC \
  -F input_mode=IMAGE \
  -F upsampling_plane=XY \
  -F quaternion_order=wxyz \
  -F ref_dir=ALL \
  -F file=@data/sample_lr.npy \
  -o output/sgsran_fcc_results.zip
```

To select another mounted checkpoint for one request, add
`-F checkpoint_path=my_fcc_checkpoint.pt`. API-supplied checkpoint paths are
restricted to `/checkpoints`.

Interactive API documentation is available at
`http://localhost:8000/docs`.

A volume request uses the same endpoint:

```bash
curl -f -X POST http://localhost:8000/v1/super-resolve \
  -F material=HCP \
  -F input_mode=VOLUME \
  -F upsampling_plane=XZ \
  -F quaternion_order=wxyz \
  -F file=@data/volume_xyz.npy \
  -o output/sgsran_hcp_volume_xz.zip
```

## One-shot container CLI

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e MPLCONFIGDIR=/tmp/matplotlib-runtime \
  -e NUMBA_CACHE_DIR=/tmp/numba-cache-runtime \
  -v "$PWD/checkpoints:/checkpoints:ro" \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/output:/output" \
  -v "$PWD/cache:/cache" \
  sgsran-ebsd:paper infer \
    --input /data/sample_lr.npy \
    --material FCC \
    --checkpoint /checkpoints/fcc_epoch_0012.pt \
    --output-dir /output/fcc_sample
```

The CUDA image can fall back to CPU with `--device cpu`, although full
inference is substantially slower.

## Run without Docker

Use Python 3.10 and PyTorch 2.5.1, then:

```bash
python -m pip install -r requirements-runtime.txt
python -m sgsran_service infer \
  --input data/sample_lr.npy \
  --material HCP \
  --checkpoint checkpoints/hcp_best_model.pt \
  --output-dir output/hcp_sample
```

## Configuration

Environment variables used by the service:

| Variable | Purpose |
|---|---|
| `SGSRAN_FCC_CHECKPOINT` | Default external FCC checkpoint |
| `SGSRAN_HCP_CHECKPOINT` | Default external HCP checkpoint |
| `SGSRAN_CHECKPOINT_ROOT` | Allowed API checkpoint directory (default `/checkpoints`) |
| `SGSRAN_CACHE_DIR` | Persistent decoder lookup cache |
| `SGSRAN_MAX_UPLOAD_BYTES` | Multipart upload limit (default 128 MiB) |
| `SGSRAN_MAX_OUTPUT_BYTES` | Maximum projected output array size (default 8 GiB) |
| `SGSRAN_MAX_PLANE_PIXELS` | Maximum input pixels in one processed plane (default 16,777,216) |
| `SGSRAN_MAX_PREVIEW_SLICES` | Maximum montage slices (default 64) |
| `SGSRAN_PREVIEW_TILE_EDGE` | Maximum preview edge per slice (default 192 px) |

Keep one Uvicorn worker per GPU. Model inference and its optimizing decoder are
serialized inside the process; loaded models are reused between requests.

## BisQue EBSDSR replacement

`Dockerfile.bisque` builds a drop-in replacement for the legacy image
`nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1`. It preserves the module name
`EBSDSR`, input name `Input Image`, and legacy outputs `Output Arr` and
`Input Output IPF`. It additionally exposes separate input/output IPFs, the
combined NPZ result bundle, and metadata.

The generated BisQue UI contains fixed dropdowns for:

- material: `HCP` or `FCC`;
- input layout: `IMAGE`, `BATCH`, or `VOLUME`;
- volume upsampling plane: `XY`, `XZ`, or `YZ`.

The plane field is ignored only in the sense that `IMAGE` and `BATCH`
validate that it is `XY`; invalid combinations fail before loading a model.

Build it with:

```bash
docker build -f Dockerfile.bisque -t ebsdsr:sgsran-volume-v0.0.3 .
```

BisQue execution uses [bisque/EBSDSR.xml](bisque/EBSDSR.xml) and
`PythonScriptWrapper.py`. The crystal type is read from the `Material Type`
MEX input and defaults to `HCP` for compatibility with the old Ti64 module.
Checkpoints remain external:

```text
SGSRAN_FCC_CHECKPOINT=/checkpoints/fcc_epoch_0012.pt
SGSRAN_HCP_CHECKPOINT=/checkpoints/hcp_best_model.pt
```

The wrapper can be tested locally without a live MEX:

```bash
docker run --rm --gpus all \
  -e SGSRAN_HCP_CHECKPOINT=/checkpoints/hcp.pt \
  -v "$PWD/checkpoints/hcp_best_model.pt:/checkpoints/hcp.pt:ro" \
  -v "$PWD/data/Ti64_LR.npy:/data/Ti64_LR.npy:ro" \
  -v "$PWD/output:/outputs" \
  -v sgsran-decoder-cache:/cache \
  ebsdsr:sgsran-volume-v0.0.3 python3 -m bisque.run_module \
    --input /data/Ti64_LR.npy --material HCP \
    --input-mode IMAGE --upsampling-plane XY --output-dir /outputs
```

For live BisQue execution, the engine invokes:

```bash
python3 PythonScriptWrapper.py --mex_url <mex-url> --bisque_token <token>
```

Do not overwrite the legacy registry tag until the new image has completed a
live MEX run. A safe candidate tag is:

```bash
docker tag ebsdsr:sgsran-volume-v0.0.3 \
  nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume
docker push nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume
```

The exact public Ti64 comparison fixture and old/new outputs are under
`test_results/bisque_ti64_lr_2026-09-29/`.
