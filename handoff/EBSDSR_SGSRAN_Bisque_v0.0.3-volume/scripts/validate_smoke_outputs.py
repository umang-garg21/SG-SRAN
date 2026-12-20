#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


FCC_HASH = "e9f3812afa07deccefea75a9bd31b1f3cf66d1e058d1590da0104cd49556e352"
HCP_HASH = "20b61e668c54930209f84ff8f726a07d1e0da444c7863c19024247f56db03db0"

EXPECTED = {
    "hcp_image": {
        "material": "HCP", "symmetry": "D6h", "input_mode": "IMAGE",
        "plane": "XY", "input_shape": [34, 112, 4],
        "output_shape": [136, 448, 4], "axis_scale": [4, 4],
        "checkpoint_sha256": HCP_HASH,
        "reference": "hcp_image/expected/Ti64_SR.npy",
    },
    "hcp_batch": {
        "material": "HCP", "symmetry": "D6h", "input_mode": "BATCH",
        "plane": "XY", "input_shape": [2, 5, 7, 4],
        "output_shape": [2, 20, 28, 4], "axis_scale": [1, 4, 4],
        "checkpoint_sha256": HCP_HASH,
        "reference": "hcp_batch/expected/Ti64_SR.npy",
    },
    "fcc_batch": {
        "material": "FCC", "symmetry": "Oh", "input_mode": "BATCH",
        "plane": "XY", "input_shape": [2, 5, 7, 4],
        "output_shape": [2, 20, 28, 4], "axis_scale": [1, 4, 4],
        "checkpoint_sha256": FCC_HASH,
        "reference": "fcc_batch/expected/Ti64_SR.npy",
    },
    "hcp_volume_xy": {
        "material": "HCP", "symmetry": "D6h", "input_mode": "VOLUME",
        "plane": "XY", "input_shape": [3, 4, 2, 4],
        "output_shape": [12, 16, 2, 4], "axis_scale": [4, 4, 1],
        "checkpoint_sha256": HCP_HASH,
        "reference": "hcp_volume/expected_xy/Ti64_SR.npy",
    },
    "hcp_volume_xz": {
        "material": "HCP", "symmetry": "D6h", "input_mode": "VOLUME",
        "plane": "XZ", "input_shape": [3, 4, 2, 4],
        "output_shape": [12, 4, 8, 4], "axis_scale": [4, 1, 4],
        "checkpoint_sha256": HCP_HASH,
        "reference": "hcp_volume/expected_xz/Ti64_SR.npy",
    },
    "hcp_volume_yz": {
        "material": "HCP", "symmetry": "D6h", "input_mode": "VOLUME",
        "plane": "YZ", "input_shape": [3, 4, 2, 4],
        "output_shape": [3, 16, 8, 4], "axis_scale": [1, 4, 4],
        "checkpoint_sha256": HCP_HASH,
        "reference": "hcp_volume/expected_yz/Ti64_SR.npy",
    },
}

REQUIRED = (
    "Ti64_SR.npy", "Ti64_LR.png", "Ti64_SR.png", "Ti64_LR_SR.png",
    "ebsd_super_resolution.npz", "metadata.json",
)


def validate(output_root: Path, fixture_root: Path, name: str, expected: dict) -> None:
    output_dir = output_root / name
    for filename in REQUIRED:
        path = output_dir / filename
        assert path.is_file() and path.stat().st_size > 0, f"Missing {path}"

    metadata = json.loads((output_dir / "metadata.json").read_text())
    fields = {
        "material": expected["material"],
        "symmetry": expected["symmetry"],
        "input_mode": expected["input_mode"],
        "upsampling_plane": expected["plane"],
        "input_shape": expected["input_shape"],
        "output_shape": expected["output_shape"],
        "axis_scale": expected["axis_scale"],
        "checkpoint_sha256": expected["checkpoint_sha256"],
    }
    for key, value in fields.items():
        assert metadata[key] == value, (name, key, metadata[key], value)

    output = np.load(output_dir / "Ti64_SR.npy", allow_pickle=False)
    assert list(output.shape) == expected["output_shape"]
    assert np.isfinite(output).all()
    norm_error = float(np.max(np.abs(np.linalg.norm(output, axis=-1) - 1.0)))
    assert norm_error < 2e-5, (name, norm_error)

    reference = np.load(fixture_root / expected["reference"], allow_pickle=False)
    np.testing.assert_allclose(output, reference, atol=1e-6, rtol=1e-6)

    with np.load(output_dir / "ebsd_super_resolution.npz", allow_pickle=False) as bundle:
        assert list(bundle["lr_quaternions"].shape) == expected["input_shape"]
        assert list(bundle["sr_quaternions"].shape) == expected["output_shape"]
        assert bundle["input_mode"].item() == expected["input_mode"]
        assert bundle["upsampling_plane"].item() == expected["plane"]
        assert bundle["axis_scale"].tolist() == expected["axis_scale"]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: validate_smoke_outputs.py OUTPUT_ROOT FIXTURE_ROOT")
    output_root, fixture_root = map(Path, sys.argv[1:])
    for name, expected in EXPECTED.items():
        validate(output_root, fixture_root, name, expected)
    print("Validated all materials, layouts, volume planes, arrays, metadata, bundles, and IPFs.")


if __name__ == "__main__":
    main()
