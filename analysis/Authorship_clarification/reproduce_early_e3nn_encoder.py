#!/usr/bin/env python3
"""Reproduce the FCC invariance test used in the early e3nn experiments.

The seed coefficients and right-action convention match the invariant tests in
the 15 January and 25 January 2026 repository snapshots. This script tests
functionality only. It cannot establish when a local copy was created or who
authored it.
"""

from __future__ import annotations

import argparse
import json
import math

import torch
from e3nn import o3


def cubic_symmetries() -> torch.Tensor:
    a = 1.0 / math.sqrt(2.0)
    h = 0.5
    return torch.tensor(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [a, a, 0, 0],
            [a, 0, a, 0],
            [a, 0, 0, a],
            [a, -a, 0, 0],
            [a, 0, -a, 0],
            [a, 0, 0, -a],
            [0, a, a, 0],
            [0, a, 0, a],
            [0, 0, a, a],
            [0, a, -a, 0],
            [0, 0, a, -a],
            [0, a, 0, -a],
            [h, h, h, h],
            [h, -h, -h, h],
            [h, -h, h, -h],
            [h, h, -h, -h],
            [h, h, h, -h],
            [h, h, -h, h],
            [h, -h, h, h],
            [h, -h, -h, -h],
        ],
        dtype=torch.float32,
    )


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def encode(quaternions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s4 = torch.zeros(9, dtype=quaternions.dtype)
    s4[4], s4[8] = 0.7638, 0.6455
    s6 = torch.zeros(13, dtype=quaternions.dtype)
    s6[6], s6[10] = 0.3536, -0.9354

    rotations = o3.quaternion_to_matrix(quaternions)
    alpha, beta, gamma = o3.matrix_to_angles(rotations)
    d4 = o3.wigner_D(4, alpha, beta, gamma)
    d6 = o3.wigner_D(6, alpha, beta, gamma)
    f4 = torch.einsum("bij,j->bi", d4, s4)
    f6 = torch.einsum("bij,j->bi", d6, s6)
    return f4, f6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    base = torch.randn(args.samples, 4)
    base = base / torch.linalg.vector_norm(base, dim=1, keepdim=True)

    symmetries = cubic_symmetries()
    equivalent = quaternion_multiply(base[:, None, :], symmetries[None, :, :])
    equivalent = equivalent.reshape(-1, 4)

    f4, f6 = encode(equivalent)
    f4 = f4.reshape(args.samples, 24, 9)
    f6 = f6.reshape(args.samples, 24, 13)
    dev4 = torch.linalg.vector_norm(f4 - f4[:, :1], dim=-1)
    dev6 = torch.linalg.vector_norm(f6 - f6[:, :1], dim=-1)

    max4 = float(dev4.max())
    max6 = float(dev6.max())
    passed = max4 < args.tolerance and max6 < args.tolerance
    result = {
        "base_orientations": args.samples,
        "equivalent_encodings": args.samples * 24,
        "l4_max_deviation": max4,
        "l4_p95_deviation": float(torch.quantile(dev4, 0.95)),
        "l6_max_deviation": max6,
        "l6_p95_deviation": float(torch.quantile(dev6, 0.95)),
        "tolerance": args.tolerance,
        "passed": passed,
        "scope": "functionality only; no chronology or authorship inference",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
