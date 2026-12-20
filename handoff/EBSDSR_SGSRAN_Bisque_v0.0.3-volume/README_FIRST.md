# EBSDSR SG-SRAN volume handoff

This folder is the complete BisQue-admin handoff for SG-SRAN v0.0.3. It can
replace the legacy EBSDSR implementation while preserving its module name,
input name, and legacy output names. It adds explicit support for a single 2D
map, a batch of independent maps, or an XYZ volume processed in the selected
XY, XZ, or YZ plane.

Nothing from the research repository is required. The folder includes the
exact tested Docker image, standalone source, both paper checkpoints, warmed
decoder caches, fixtures, expected outputs, checksums, and admin scripts.

## Quick start

From this directory:

```bash
./scripts/verify_checksums.sh
./scripts/load_image.sh
GPU_DEVICE=all ./scripts/smoke_test.sh
```

On a multi-GPU worker, select one GPU, for example:

```bash
GPU_DEVICE=device=7 ./scripts/smoke_test.sh
```

The local image and safe registry candidate are:

```text
local:     ebsdsr:sgsran-volume-v0.0.3
candidate: nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume
image ID:  sha256:93f84af0768869f9e399ad209daea7cdff8013c9d290719d656383bf6f4de7e2
```

Do not replace `v0.0.1` until a live staging MEX succeeds. See
`ADMIN_DEPLOYMENT.md` for registration, mounts, environment, acceptance, and
rollback steps.

## Included artifacts

- `docker-image/ebsdsr_sgsran-volume-v0.0.3.tar.gz`: exact prebuilt image.
- `source/`: standalone build context and BisQue wrapper.
- `checkpoints/`: exact FCC and HCP paper checkpoints.
- `decoder-cache/`: warmed FCC and HCP lookup tables; the application can also
  regenerate these automatically.
- `fixtures/`: IMAGE, odd-size BATCH, and XYZ VOLUME inputs plus tested output.
- `scripts/`: integrity, image load/build, smoke-test, and guarded push scripts.
- `CHECKSUMS.sha256`: SHA-256 for immutable handoff contents.

## Input contract

Input must be a numerical quaternion `.npy` or `.npz` resource. An RGB/IPF
image cannot be used as model input because it no longer contains the complete
orientation data. Quaternions are scalar-first `(w,x,y,z)` by default.

| Mode | Accepted scalar-last layout | Channel-first layout | Output |
|---|---|---|---|
| IMAGE | `(H,W,4)` | `(4,H,W)` | `(4H,4W,4)` |
| BATCH | `(N,H,W,4)` | `(N,4,H,W)` | `(N,4H,4W,4)` |
| VOLUME XY | `(X,Y,Z,4)` | `(4,X,Y,Z)` | `(4X,4Y,Z,4)` |
| VOLUME XZ | `(X,Y,Z,4)` | `(4,X,Y,Z)` | `(4X,Y,4Z,4)` |
| VOLUME YZ | `(X,Y,Z,4)` | `(4,X,Y,Z)` | `(X,4Y,4Z,4)` |

Rank-four input is deliberately explicit: the user must choose BATCH or
VOLUME. IMAGE and BATCH accept XY only. The BisQue descriptor provides fixed
dropdowns for material, input mode, and plane.

## Output contract

The six BisQue outputs remain stable for every mode:

- `Output Arr` (`Ti64_SR.npy`): complete SR array, including all batch entries
  or the full volume. The legacy filename is retained for compatibility even
  for FCC.
- `Input Output IPF`: bounded input/output slice montage with the correct key.
- `Input IPF`: bounded LR slice montage with the correct key.
- `Output IPF`: bounded SR slice montage with the correct key.
- `Result Bundle`: compressed NPZ containing complete LR/SR arrays, material,
  mode, selected plane, axis scale, and slice axis.
- `Metadata`: JSON containing shapes, plane geometry, preview slice indices,
  checkpoint hash, and runtime versions.

The complete numerical output is never reduced to the preview montage.
Volume slices are processed sequentially and written to a disk-backed output,
so volume depth does not multiply GPU memory use.

## Paper identities

```text
FCC checkpoint SHA-256:
e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352

HCP checkpoint SHA-256:
20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0
```

FCC uses cubic `Oh`; HCP uses hexagonal `D6h`.

