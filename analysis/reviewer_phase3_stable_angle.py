"""Stable symmetry-aware quaternion angles for reviewer Phase 3 controls."""

from __future__ import annotations

import numpy as np


def _normalize(quaternions: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(quaternions, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] != 4 or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite quaternions with four components")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError(f"{name} contains a zero quaternion")
    return values / norms


def _hamilton(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def symmetry_misorientation_degrees(
    pred: np.ndarray, target: np.ndarray, operators: np.ndarray
) -> np.ndarray:
    """Return min_S angle between ``pred`` and ``S * target`` in degrees.

    Quaternions use scalar-first Hamilton convention. ``operators`` must be the
    same effective operator array supplied to the existing metric. Relative
    rotations use ``conjugate(pred) * (operator * target)``; ``atan2`` avoids
    the loss of angular precision caused by ``arccos(dot)`` near dot=1.
    """
    pred = _normalize(pred, "pred")
    target = _normalize(target, "target")
    operators = _normalize(operators, "operators")
    if pred.shape[-1] != 4:
        raise ValueError("pred must have shape (..., 4)")
    if target.shape != pred.shape:
        raise ValueError("pred and target must have identical shapes")
    if operators.ndim != 2 or operators.shape[1] != 4:
        raise ValueError("operators must have shape (n_operators, 4)")
    if operators.shape[0] == 0:
        raise ValueError("operators must contain at least one quaternion")

    pred_flat = pred.reshape(-1, 4)
    target_flat = target.reshape(-1, 4)
    op = operators[:, None, :]
    transformed_target = _hamilton(op, target_flat[None, :, :])
    pred_conjugate = pred_flat.copy()
    pred_conjugate[:, 1:] *= -1.0
    relative = _hamilton(pred_conjugate[None, :, :], transformed_target)
    radians = 2.0 * np.arctan2(
        np.linalg.norm(relative[..., 1:], axis=-1), np.abs(relative[..., 0])
    )
    return np.rad2deg(np.min(radians, axis=0)).reshape(pred.shape[:-1])
