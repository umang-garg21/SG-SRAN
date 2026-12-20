import hashlib
import json

import numpy as np
import pytest

from analysis import run_reviewer_phase3_decoder_diagnostics as diagnostics


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_phase3_inputs(tmp_path, monkeypatch):
    tables = {}
    runtime_materials = {}
    archive_rows = {}
    for crystal, group in (("fcc", "O"), ("hcp", "D6")):
        monkeypatch.setitem(
            diagnostics.TABLES,
            crystal,
            {"group": group, "rows": 4, "features": 2},
        )
        q_path = tmp_path / f"{crystal}_quats.npy"
        feature_path = tmp_path / f"{crystal}_features.npy"
        metadata_path = tmp_path / f"{crystal}_metadata.json"
        q_path.write_bytes(f"{crystal} quaternion table".encode())
        feature_path.write_bytes(f"{crystal} feature table".encode())
        metadata_path.write_text("{}\n", encoding="utf-8")

        runtime_record = {
            "crystal": crystal,
            "quaternion_path": str(q_path.resolve()),
            "feature_path": str(feature_path.resolve()),
            "metadata_path": str(metadata_path.resolve()),
            "quaternion_sha256": _sha256(q_path),
            "feature_sha256": _sha256(feature_path),
            "metadata_sha256": _sha256(metadata_path),
        }
        runtime_materials[crystal] = runtime_record
        tables[crystal] = {
            "group": group,
            "table_rows": 4,
            "feature_dim": 2,
            "nested": True,
            "requested_fractions": [0.25, 0.5],
            "selected_rows": {"25%": 1, "50%": 2},
            "quaternion_table_sha256": runtime_record["quaternion_sha256"],
            "feature_table_sha256": runtime_record["feature_sha256"],
            "metadata_sha256": runtime_record["metadata_sha256"],
            "quaternion_path": runtime_record["quaternion_path"],
            "feature_path": runtime_record["feature_path"],
            "metadata_file": runtime_record["metadata_path"],
        }
        archive_rows[f"{crystal}_1"] = np.array([0], dtype=np.int32)
        archive_rows[f"{crystal}_2"] = np.array([0, 1], dtype=np.int32)

    archive_path = tmp_path / "rows.npz"
    np.savez(archive_path, **archive_rows)
    identity_path = tmp_path / "identity.json"
    identity_path.write_text(
        json.dumps({"schema_version": 1, "materials": runtime_materials}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "rows.json"
    manifest_path.write_text(
        json.dumps(
            {
                "row_indices_file": str(archive_path.resolve()),
                "row_indices_sha256": _sha256(archive_path),
                "seed": 42,
                "runtime_identity_file": str(identity_path.resolve()),
                "runtime_identity_sha256": _sha256(identity_path),
                "tables": tables,
            }
        ),
        encoding="utf-8",
    )
    return archive_path, manifest_path, identity_path, tables, runtime_materials


def test_dictionary_manifest_hash_schema_matches_runtime_identity(tmp_path, monkeypatch):
    archive, manifest, identity, _, _ = _make_phase3_inputs(tmp_path, monkeypatch)

    rows, _, _, _, _ = diagnostics.load_validated_dictionary_rows(
        archive, manifest, identity
    )

    assert set(rows) == {"fcc_1", "fcc_2", "hcp_1", "hcp_2"}


def test_dictionary_manifest_rejects_mismatched_runtime_table_path(
    tmp_path, monkeypatch
):
    _, _, _, tables, runtime_materials = _make_phase3_inputs(tmp_path, monkeypatch)
    changed = dict(tables["fcc"])
    changed["metadata_file"] = str(tmp_path / "different_metadata.json")

    with pytest.raises(AssertionError, match="metadata_file differs"):
        diagnostics.validate_runtime_table_record(
            changed, runtime_materials["fcc"], "fcc"
        )
