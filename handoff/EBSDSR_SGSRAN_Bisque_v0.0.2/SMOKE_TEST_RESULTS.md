# Validation record

Validation was completed on 2026-09-29 using the exact packaged image
`sha256:e3514e1769d13336045fab82ff4d19a55ac764d442d1129a2773938f086625a5`.

## Automated tests

```text
..........                                                               [100%]
10 passed
```

The tests include strict CPU loading of the packaged FCC and HCP checkpoints.

## Full Docker inference tests

Both tests used `scripts/smoke_test.sh` with NVIDIA GPU execution.

```text
HCP input:       fixtures/hcp_bisque_exact/input/Ti64_LR.npy
HCP input shape: 34 x 112 x 4
HCP output:      136 x 448 x 4
HCP symmetry:    D6h
HCP checkpoint:  20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0

FCC input:       fixtures/fcc_in718/IN718_LR.npy
FCC input shape: 64 x 64 x 4
FCC output:      256 x 256 x 4
FCC symmetry:    Oh
FCC checkpoint:  e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352
```

For both materials, validation confirmed:

- finite, unit-normalized output quaternions;
- correct 4-by-4 spatial output shape;
- correct material and symmetry metadata;
- exact packaged checkpoint hash;
- super-resolved `.npy` output;
- LR/SR `.npz` result bundle;
- input IPF, output IPF, and combined comparison PNGs;
- metadata JSON.

The HCP fixture also contains the output from the original
`nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.1` image and a legacy/new comparison.
The FCC expected outputs are under `fixtures/fcc_in718/expected`.

Live BisQue MEX execution was not performed because MEX credentials and module
registration are deployment-environment responsibilities. The packaged
`PythonScriptWrapper.py` was retained with the legacy argument contract, and
its fetch/output paths were locally exercised.
