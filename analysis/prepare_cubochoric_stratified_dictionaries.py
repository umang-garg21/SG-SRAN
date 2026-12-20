#!/usr/bin/env python3
"""Build nested, cubochoric-stratified row selections for decoder diagnostics."""

from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
from orix.quaternion import OrientationRegion, symmetry
from orix.sampling import uniform_SO3_sample
from orix.sampling._cubochoric_sampling import resolution_to_semi_edge_steps


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "out" / "decoder_lookup_tables"
OUTPUT_DIR = ROOT / "analysis" / "out" / "reviewer_phase3"
BIN_COUNT = 12
SEED = 42
TARGETS = (0.25, 0.50)

TABLES = {
    "fcc": {
        "group": "O",
        "point_group": symmetry.Oh,
        "rows": 857_973,
        "features": 9,
    },
    "hcp": {
        "group": "D6",
        "point_group": symmetry.D6h,
        "rows": 1_714_093,
        "features": 40,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cubochoric_row_indices(
    spec: dict[str, object], runtime_record: dict[str, object]
) -> tuple[np.ndarray, dict[str, object]]:
    q_path = Path(str(runtime_record["quaternion_path"]))
    feat_path = Path(str(runtime_record["feature_path"]))
    meta_path = Path(str(runtime_record["metadata_path"]))
    if sha256(q_path) != runtime_record["quaternion_sha256"]:
        raise AssertionError(f"Runtime quaternion table changed after identity capture: {q_path}")
    if sha256(feat_path) != runtime_record["feature_sha256"]:
        raise AssertionError(f"Runtime feature table changed after identity capture: {feat_path}")
    if sha256(meta_path) != runtime_record["metadata_sha256"]:
        raise AssertionError(f"Runtime metadata changed after identity capture: {meta_path}")
    table_q = np.load(q_path, mmap_mode="r", allow_pickle=False)
    table_feat = np.load(feat_path, mmap_mode="r", allow_pickle=False)
    metadata = json.loads(meta_path.read_text())

    if table_q.shape != (int(spec["rows"]), 4):
        raise AssertionError(f"Unexpected quaternion table shape: {table_q.shape}")
    if table_feat.shape != (int(spec["rows"]), int(spec["features"])):
        raise AssertionError(f"Unexpected feature table shape: {table_feat.shape}")
    if metadata != runtime_record["expected_metadata"]:
        raise AssertionError(f"Runtime table metadata differs from captured model metadata: {meta_path}")
    if metadata.get("group_name") != spec["group"] or metadata.get("max_table_rows") is not None:
        raise AssertionError(f"Unexpected table metadata: {metadata}")
    if metadata.get("embedding_mode") != "direct_reynolds" or metadata.get("metric_calibration", {}).get("metric_calibration") != "isometric":
        raise AssertionError(f"Table is not the production locally calibrated direct-Reynolds table: {metadata}")

    raw = uniform_SO3_sample(1, method="cubochoric", unique=False)
    region = OrientationRegion.from_symmetry(spec["point_group"])
    in_fz = np.asarray(raw < region, dtype=bool).reshape(-1)
    filtered = raw[in_fz]
    unique, first_indices = filtered.unique(return_index=True)
    sampled_q = np.asarray(unique.data, dtype=np.float64).reshape(-1, 4).astype(np.float32)
    sampled_q /= np.maximum(np.linalg.norm(sampled_q, axis=1, keepdims=True), 1e-12)
    sampled_q *= np.where(sampled_q[:, :1] < 0, -1.0, 1.0)
    if sampled_q.shape != table_q.shape:
        raise AssertionError(f"Cubochoric sample shape differs from cached table: {sampled_q.shape} vs {table_q.shape}")
    max_quaternion_difference = float(np.max(np.abs(sampled_q - table_q)))
    if max_quaternion_difference > 2e-7:
        raise AssertionError(
            f"Cubochoric sample order differs from cached table: shape={sampled_q.shape}, "
            f"max_abs={max_quaternion_difference}"
        )

    linear_indices = np.flatnonzero(in_fz)[np.asarray(first_indices, dtype=np.int64)]
    semi_edge_steps = int(resolution_to_semi_edge_steps(1))
    grid_side = 2 * semi_edge_steps
    if raw.size != grid_side**3:
        raise AssertionError(f"Unexpected cubochoric grid size: {raw.size} vs {grid_side**3}")
    ijk = np.column_stack(np.unravel_index(linear_indices, (grid_side,) * 3)).astype(np.int32)
    bin_ijk = np.minimum(ijk * BIN_COUNT // grid_side, BIN_COUNT - 1)
    flat_bins = np.ravel_multi_index(bin_ijk.T, (BIN_COUNT,) * 3)

    sort_order = np.argsort(flat_bins, kind="stable")
    sorted_bins = flat_bins[sort_order]
    unique_bins, starts, counts = np.unique(
        sorted_bins, return_index=True, return_counts=True
    )
    rng = np.random.default_rng(SEED)
    bin_order = rng.permutation(len(unique_bins))
    stratum_rows: list[np.ndarray] = []
    for start, count in zip(starts, counts):
        members = sort_order[start : start + count].copy()
        rng.shuffle(members)
        stratum_rows.append(members)

    priority = np.empty(len(table_q), dtype=np.int32)
    cursor = 0
    for depth in range(int(counts.max())):
        for bin_id in bin_order:
            members = stratum_rows[int(bin_id)]
            if depth < len(members):
                priority[cursor] = members[depth]
                cursor += 1
    if cursor != len(priority) or len(np.unique(priority)) != len(priority):
        raise AssertionError("Stratified priority is not a permutation of the table rows")

    selection = {int(np.floor(len(priority) * fraction)): fraction for fraction in TARGETS}
    row_selections = {
        count: priority[:count].copy()
        for count in sorted(selection)
    }
    for count, indices in row_selections.items():
        if len(indices) != count or len(np.unique(indices)) != count:
            raise AssertionError(f"Invalid {selection[count]:.0%} row selection")

    report = {
        "group": spec["group"],
        "table_rows": len(table_q),
        "feature_dim": table_feat.shape[1],
        "cubochoric_resolution": 1,
        "semi_edge_steps": semi_edge_steps,
        "grid_side": grid_side,
        "strata": [BIN_COUNT] * 3,
        "nonempty_strata": int(len(unique_bins)),
        "seed": SEED,
        "requested_fractions": list(TARGETS),
        "selected_rows": {f"{fraction:.0%}": count for count, fraction in selection.items()},
        "nested": True,
        "max_abs_quaternion_difference_from_cached_table": max_quaternion_difference,
        "quaternion_table_sha256": sha256(q_path),
        "feature_table_sha256": sha256(feat_path),
        "metadata_sha256": sha256(meta_path),
        "quaternion_path": str(q_path),
        "feature_path": str(feat_path),
        "metadata_file": str(meta_path),
        "runtime_expected_metadata": runtime_record["expected_metadata"],
    }
    return priority, {**report, "row_selections": row_selections}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-identity", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    return parser.parse_args()


def build_row_archive(identity_path: Path, arrays_path: Path, manifest_path: Path) -> dict[str, object]:
    identity_path = identity_path.resolve()
    arrays_path = arrays_path.resolve()
    manifest_path = manifest_path.resolve()
    if not identity_path.is_file():
        raise FileNotFoundError(identity_path)
    if arrays_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite a runtime-specific row archive or manifest")
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    identity = json.loads(identity_path.read_text())
    if identity.get("schema_version") != 1:
        raise AssertionError("Unsupported runtime identity schema")

    arrays: dict[str, np.ndarray] = {}
    manifest: dict[str, object] = {
        "method": "Round-robin stratification over 12x12x12 bins of the original resolution-1 cubochoric grid; rows within each bin shuffled with the fixed seed.",
        "source_order_check": "Reconstructed orix fundamental-zone sampling and stable unique indices; quaternion row order must match the cached production table.",
        "seed": SEED,
        "runtime_identity_file": str(identity_path),
        "runtime_identity_sha256": sha256(identity_path),
        "tables": {},
    }

    for name, spec in TABLES.items():
        candidates = [
            record
            for record in identity.get("materials", {}).values()
            if record.get("crystal") == name
        ]
        if len(candidates) != 1:
            raise AssertionError(f"Expected exactly one runtime identity for {name}; found {len(candidates)}")
        runtime_record = candidates[0]
        if runtime_record.get("group") != spec["group"]:
            raise AssertionError(f"Runtime symmetry mismatch for {name}: {runtime_record.get('group')}")
        _priority, result = cubochoric_row_indices(spec, runtime_record)
        row_selections = result.pop("row_selections")
        for count, rows in row_selections.items():
            arrays[f"{name}_{count}"] = rows
        manifest["tables"][name] = result
        del _priority

    with arrays_path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    manifest["row_indices_file"] = str(arrays_path)
    manifest["row_indices_sha256"] = sha256(arrays_path)
    with manifest_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    args = parse_args()
    manifest = build_row_archive(args.runtime_identity, args.output_npz, args.output_manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
