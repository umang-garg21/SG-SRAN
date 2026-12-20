#!/usr/bin/env python3
"""Recover HR crop origins within retained full source maps for reviewer checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.symmetry_utils import proper_symmetry_quaternions


DATASETS = (
    (
        "IN718",
        Path("/data/home/umang/Materials/Materials_data_mount/datasets/IN718_QSR_x4"),
        "Oh",
    ),
    (
        "Ti-6Al-4V",
        Path("/data/home/umang/Materials/Materials_data_mount/datasets/Ti64_DIC_Mclean_QSR_x4"),
        "D6h",
    ),
)
SPLITS = ("Train", "Val", "Test")
MATCH_TOLERANCE_DEG = 0.05
CORNER_DOT_TOLERANCE = 2e-6


def left_multiply_matrices(operators: np.ndarray) -> np.ndarray:
    """Matrices L(q) such that L(q) @ p is the Hamilton product q * p."""
    w, x, y, z = operators.T
    return np.stack(
        [
            np.stack([w, -x, -y, -z], axis=1),
            np.stack([x, w, -z, y], axis=1),
            np.stack([y, z, w, -x], axis=1),
            np.stack([z, -y, x, w], axis=1),
        ],
        axis=1,
    ).astype(np.float64)


def normalize_quaternions(values: np.ndarray) -> np.ndarray:
    q = np.asarray(values, dtype=np.float64)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def pack_quaternion_keys(values: np.ndarray, shift: float) -> np.ndarray:
    codes = np.rint((np.asarray(values) + shift) * 1000.0).astype(np.int16)
    unsigned = codes.view(np.uint16).astype(np.uint64)
    return (
        (unsigned[..., 0] << 48)
        | (unsigned[..., 1] << 32)
        | (unsigned[..., 2] << 16)
        | unsigned[..., 3]
    )


def equivalent_dot_scores(
    target: np.ndarray, source: np.ndarray, matrices: np.ndarray
) -> np.ndarray:
    """Maximum absolute quaternion dot after proper left crystal actions."""
    target = np.asarray(target, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    if target.ndim == 1 and source.ndim == 2:
        target_orbit = np.einsum("i,oij->oj", target, matrices)
        return np.clip(np.max(np.abs(target_orbit @ source.T), axis=0), 0.0, 1.0)

    if target.ndim == 2 and source.ndim == 3:
        target_orbit = np.einsum("pi,oij->poj", target, matrices)
        dots = np.einsum("poj,cpj->cpo", target_orbit, source)
        return np.clip(np.max(np.abs(dots), axis=-1), 0.0, 1.0)

    if target.shape != source.shape or target.shape[-1] != 4:
        raise ValueError(f"Incompatible quaternion fields: {target.shape} and {source.shape}")

    target_flat = target.reshape(-1, 4)
    source_flat = source.reshape(-1, 4)
    scores = np.empty(len(target_flat), dtype=np.float64)
    chunk_size = 8192
    for start in range(0, len(target_flat), chunk_size):
        end = min(start + chunk_size, len(target_flat))
        target_orbit = np.einsum(
            "pi,oij->poj", target_flat[start:end], matrices
        )
        dots = np.einsum(
            "poi,pi->po", target_orbit, source_flat[start:end]
        )
        scores[start:end] = np.max(np.abs(dots), axis=-1)
    return np.clip(scores.reshape(target.shape[:-1]), 0.0, 1.0)


def match_crop(
    source: np.ndarray, target: np.ndarray, matrices: np.ndarray
) -> tuple[list[tuple[int, int]], dict[str, float]]:
    source = normalize_quaternions(source)
    target = normalize_quaternions(target)
    src_h, src_w = source.shape[:2]
    patch_h, patch_w = target.shape[:2]
    if patch_h > src_h or patch_w > src_w:
        return [], {"full_max_error_deg": math.nan, "full_p95_error_deg": math.nan}

    # Hash both half-bin-shifted grids. Equivalent quaternions differ only by
    # float32 roundoff; either grid catches that small difference without a
    # 24-operator comparison against every source-map pixel.
    source_flat = source.reshape(-1, 4)
    sorted_keys: list[np.ndarray] = []
    sorted_indices: list[np.ndarray] = []
    for shift in (0.0, 0.0005):
        keys = pack_quaternion_keys(source_flat, shift)
        order = np.argsort(keys, kind="stable")
        sorted_keys.append(keys[order])
        sorted_indices.append(order)

    corner_orbit = np.einsum("i,oij->oj", target[0, 0], matrices)
    corner_orbit = np.concatenate([corner_orbit, -corner_orbit], axis=0)
    candidate_indices: set[int] = set()
    for orbit in corner_orbit:
        for grid, shift in enumerate((0.0, 0.0005)):
            key = pack_quaternion_keys(orbit, shift)
            lo = int(np.searchsorted(sorted_keys[grid], key, side="left"))
            hi = int(np.searchsorted(sorted_keys[grid], key, side="right"))
            if hi > lo:
                candidate_indices.update(
                    int(index) for index in sorted_indices[grid][lo:hi]
                )
    candidates = [
        (index // src_w, index % src_w)
        for index in candidate_indices
        if index // src_w + patch_h <= src_h and index % src_w + patch_w <= src_w
    ]
    candidates.sort()

    for step in (64, 32, 16, 8, 4, 1):
        if len(candidates) <= 1:
            break
        points = [
            (y, x)
            for y in sorted(set(range(0, patch_h, step)) | {patch_h - 1})
            for x in sorted(set(range(0, patch_w, step)) | {patch_w - 1})
        ]
        target_points = np.stack([target[y, x] for y, x in points])
        starts = np.asarray(candidates, dtype=np.int64)
        ys = np.asarray([point[0] for point in points], dtype=np.int64)
        xs = np.asarray([point[1] for point in points], dtype=np.int64)
        source_points = source[starts[:, 0, None] + ys, starts[:, 1, None] + xs]
        scores = equivalent_dot_scores(target_points, source_points, matrices)
        candidates = [
            candidates[i]
            for i in np.flatnonzero(np.all(scores >= 1.0 - CORNER_DOT_TOLERANCE, axis=1))
        ]

    passing: list[tuple[int, int]] = []
    passing_errors: list[np.ndarray] = []
    for start_y, start_x in candidates:
        window = source[start_y : start_y + patch_h, start_x : start_x + patch_w]
        scores = equivalent_dot_scores(target, window, matrices)
        errors = np.rad2deg(2.0 * np.arccos(scores))
        if float(errors.max()) <= MATCH_TOLERANCE_DEG:
            passing.append((start_y, start_x))
            passing_errors.append(errors)

    if len(passing_errors) == 1:
        errors = passing_errors[0]
        diagnostics = {
            "full_max_error_deg": float(errors.max()),
            "full_p95_error_deg": float(np.percentile(errors, 95)),
        }
    else:
        diagnostics = {"full_max_error_deg": math.nan, "full_p95_error_deg": math.nan}
    return passing, diagnostics


def source_map_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reconstruct_one(
    label: str,
    split: str,
    root: Path,
    hr_path: Path,
    matrices: np.ndarray,
) -> tuple[dict[str, Any], str]:
    org_path = root / split / "Original_Data" / hr_path.name.replace("_hr_", "_org_")
    lr_path = root / split / "LR_Data" / hr_path.name.replace("_hr_", "_lr_")
    if not org_path.is_file() or not lr_path.is_file():
        raise FileNotFoundError(f"Missing paired input for {hr_path}")

    source = np.load(org_path, mmap_mode="r")
    hr = np.load(hr_path, mmap_mode="r")
    lr = np.load(lr_path, mmap_mode="r")
    if any(a.ndim != 3 or a.shape[-1] != 4 for a in (source, hr, lr)):
        raise ValueError(f"Expected quaternion-last rank-3 arrays: {org_path}, {hr_path}, {lr_path}")

    source_hash = source_map_sha256(org_path)
    origins, diagnostics = match_crop(source, hr, matrices)
    lr_matches_stride = np.array_equal(np.asarray(lr), np.asarray(hr)[::4, ::4])
    if not lr_matches_stride:
        raise AssertionError(f"LR is not exactly the stride-4 HR sample: {lr_path}")

    if len(origins) == 1:
        y0, x0 = origins[0]
        status = "unique_match"
    elif len(origins) > 1:
        y0 = x0 = None
        status = "ambiguous_match"
    else:
        y0 = x0 = None
        status = "unmatched"
    return (
        {
            "dataset": label,
            "split": split,
            "hr_file": hr_path.name,
            "original_file": org_path.name,
            "source_map_sha256": source_hash,
            "source_map_height": int(source.shape[0]),
            "source_map_width": int(source.shape[1]),
            "crop_height": int(hr.shape[0]),
            "crop_width": int(hr.shape[1]),
            "crop_y0_in_original_map": y0,
            "crop_x0_in_original_map": x0,
            "candidate_count_after_full_check": len(origins),
            "match_status": status,
            "symmetry_equivalent_max_error_deg": diagnostics["full_max_error_deg"],
            "symmetry_equivalent_p95_error_deg": diagnostics["full_p95_error_deg"],
            "lr_equals_hr_stride4": lr_matches_stride,
        },
        source_hash,
    )


def reconstruct_dataset(
    label: str, root: Path, symmetry: str, workers: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not (root / "dataset_info.json").is_file():
        raise FileNotFoundError(root / "dataset_info.json")
    matrices = left_multiply_matrices(proper_symmetry_quaternions(symmetry))
    files = [
        (split, hr_path)
        for split in SPLITS
        for hr_path in sorted((root / split / "HR_Data").glob("*.npy"))
    ]
    rows: list[dict[str, Any]] = []
    hashes: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(reconstruct_one, label, split, root, hr_path, matrices): (split, hr_path)
            for split, hr_path in files
        }
        for done, future in enumerate(as_completed(futures), start=1):
            split, hr_path = futures[future]
            row, source_hash = future.result()
            rows.append(row)
            hashes.setdefault(source_hash, []).append(f"{split}/{row['original_file']}")
            if done % 100 == 0 or done == len(files):
                print(f"{label}: matched {done}/{len(files)} maps", flush=True)
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["hr_file"]))

    hash_groups = [files for files in hashes.values() if len(files) > 1]
    summary = {
        "dataset": label,
        "dataset_root": str(root),
        "symmetry_used_for_equivalence": symmetry,
        "proper_operator_count": int(len(matrices)),
        "files_checked": len(rows),
        "unique_matches": sum(row["match_status"] == "unique_match" for row in rows),
        "ambiguous_matches": sum(row["match_status"] == "ambiguous_match" for row in rows),
        "unmatched": sum(row["match_status"] == "unmatched" for row in rows),
        "lr_stride4_exact_matches": sum(row["lr_equals_hr_stride4"] for row in rows),
        "duplicate_full_source_map_hash_groups": hash_groups,
        "coordinate_scope": "crop origin within the paired retained Original_Data map; not a global scan coordinate",
        "match_validation": {
            "all_hr_pixels_compared": True,
            "comparison": "maximum absolute quaternion dot over proper symmetry actions, identifying q and -q",
            "maximum_angular_tolerance_deg": MATCH_TOLERANCE_DEG,
            "corner_prefilter_dot_tolerance": CORNER_DOT_TOLERANCE,
        },
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis/out/reviewer_phase2_crop_reconstruction"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; choose another path or pass --overwrite: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    summaries = []
    for label, root, symmetry in DATASETS:
        rows, summary = reconstruct_dataset(label, root, symmetry, args.workers)
        all_rows.extend(rows)
        summaries.append(summary)

    fieldnames = list(all_rows[0])
    with (args.out_dir / "crop_origins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    combined = {
        "method": "Recover each HR crop by matching every pixel to its correspondingly named retained full source map modulo proper crystal symmetry.",
        "datasets": summaries,
        "total_files_checked": len(all_rows),
        "total_unique_matches": sum(item["unique_matches"] for item in summaries),
        "total_ambiguous_matches": sum(item["ambiguous_matches"] for item in summaries),
        "total_unmatched": sum(item["unmatched"] for item in summaries),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
