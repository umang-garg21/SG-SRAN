# Validation record

Validated on 2026-10-21 with NVIDIA Docker on GPU 7.

## Automated source tests

```text
18 passed
```

Coverage includes input layout normalization, rank-four ambiguity rejection,
all volume planes, disk-backed artifact shapes, metadata/NPZ fields, output
limits, BisQue descriptor options, wrapper pass-through, checkpoint strict
loading, and the four-pixel preview-axis edge case.

## Real container/checkpoint tests

| Material | Mode | Plane | Input shape | Output shape | Result |
|---|---|---|---|---|---|
| HCP | IMAGE | XY | `(34,112,4)` | `(136,448,4)` | pass |
| HCP | IMAGE | XY | `(1,1,4)` | `(4,4,4)` | pass |
| HCP | BATCH | XY | `(2,5,7,4)` | `(2,20,28,4)` | pass |
| FCC | BATCH | XY | `(2,5,7,4)` | `(2,20,28,4)` | pass |
| HCP | VOLUME | XY | `(3,4,2,4)` | `(12,16,2,4)` | pass |
| HCP | VOLUME | XZ | `(3,4,2,4)` | `(12,4,8,4)` | pass |
| HCP | VOLUME | YZ | `(3,4,2,4)` | `(3,16,8,4)` | pass |

All tested outputs were finite and normalized, with maximum unit-norm error
`1.1920928955078125e-07`. All PNG views were produced. The full prior HCP
BisQue fixture matched the v0.0.2 numerical output with `allclose(atol=1e-6,
rtol=1e-6)`; maximum component difference was `1.1920928955078125e-07`.

Exact final image:

```text
sha256:93f84af0768869f9e399ad209daea7cdff8013c9d290719d656383bf6f4de7e2
```

A live MEX against the target BisQue server remains the administrator's final
staging acceptance step because it requires site credentials and scheduler
configuration.

