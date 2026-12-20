#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import numpy as np


EXPECTED = {
    "hcp": {
        "material": "HCP",
        "symmetry": "D6h",
        "input_shape": [34, 112, 4],
        "output_shape": [136, 448, 4],
        "checkpoint_sha256": "20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0",
    },
    "fcc": {
        "material": "FCC",
        "symmetry": "Oh",
        "input_shape": [64, 64, 4],
        "output_shape": [256, 256, 4],
        "checkpoint_sha256": "e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352",
    },
}

REQUIRED = (
    "Ti64_SR.npy",
    "Ti64_LR.png",
    "Ti64_SR.png",
    "Ti64_LR_SR.png",
    "ebsd_super_resolution.npz",
    "metadata.json",
)


def validate(root: Path, name: str, expected: dict) -> None:
    output_dir = root / name
    for filename in REQUIRED:
        path = output_dir / filename
        assert path.is_file() and path.stat().st_size > 0, f"Missing {path}"

    metadata = json.loads((output_dir / "metadata.json").read_text())
    for key in ("material", "symmetry", "input_shape", "output_shape", "checkpoint_sha256"):
        assert metadata[key] == expected[key], (name, key, metadata[key], expected[key])

    sr = np.load(output_dir / "Ti64_SR.npy", allow_pickle=False)
    assert list(sr.shape) == expected["output_shape"], (name, sr.shape)
    assert np.isfinite(sr).all(), f"Non-finite values in {name} output"
    norms = np.linalg.norm(sr, axis=-1)
    assert float(np.max(np.abs(norms - 1.0))) < 2e-5, (name, norms.min(), norms.max())

    bundle = np.load(output_dir / "ebsd_super_resolution.npz", allow_pickle=False)
    assert list(bundle["lr_quaternions"].shape) == expected["input_shape"]
    assert list(bundle["sr_quaternions"].shape) == expected["output_shape"]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_smoke_outputs.py OUTPUT_ROOT")
    root = Path(sys.argv[1])
    for name, expected in EXPECTED.items():
        validate(root, name, expected)
    print("Validated FCC and HCP arrays, metadata, bundles, and IPF renders.")


if __name__ == "__main__":
    main()

