from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sgsran_service import core


def test_normalize_hwc_and_xyzw() -> None:
    xyzw = np.zeros((2, 3, 4), dtype=np.float64)
    xyzw[..., 3] = 2.0
    result = core.normalize_quaternion_map(xyzw, quaternion_order="xyzw")
    assert result.shape == (2, 3, 4)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[..., 0], 1.0)
    np.testing.assert_allclose(result[..., 1:], 0.0)


def test_normalize_chw_and_hemisphere() -> None:
    chw = np.zeros((4, 2, 3), dtype=np.float32)
    chw[0] = -3.0
    result = core.normalize_quaternion_map(chw)
    assert result.shape == (2, 3, 4)
    np.testing.assert_allclose(result[..., 0], 1.0)


def test_rejects_bad_quaternions() -> None:
    with pytest.raises(ValueError, match="zero-length"):
        core.normalize_quaternion_map(np.zeros((2, 2, 4), dtype=np.float32))
    invalid = np.zeros((2, 2, 4), dtype=np.float32)
    invalid[..., 0] = 1.0
    invalid[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        core.normalize_quaternion_map(invalid)


def test_normalize_batch_and_volume_channel_first() -> None:
    batch = np.zeros((2, 4, 3, 5), dtype=np.float32)
    batch[:, 0] = 2.0
    normalized_batch = core.normalize_quaternion_data(batch, input_mode="BATCH")
    assert normalized_batch.shape == (2, 3, 5, 4)
    np.testing.assert_allclose(normalized_batch[..., 0], 1.0)

    volume = np.zeros((4, 2, 3, 5), dtype=np.float32)
    volume[0] = -3.0
    normalized_volume = core.normalize_quaternion_data(volume, input_mode="VOLUME")
    assert normalized_volume.shape == (2, 3, 5, 4)
    np.testing.assert_allclose(normalized_volume[..., 0], 1.0)


def test_rank4_auto_requires_explicit_layout() -> None:
    data = np.zeros((2, 3, 5, 4), dtype=np.float32)
    data[..., 0] = 1.0
    with pytest.raises(ValueError, match="ambiguous"):
        core.normalize_quaternion_data(data, input_mode="AUTO")


def test_load_npz_recognized_key(tmp_path: Path) -> None:
    path = tmp_path / "map.npz"
    source = np.zeros((2, 3, 4), dtype=np.float32)
    source[..., 0] = 1.0
    np.savez(path, lr_quaternions=source, unrelated=np.asarray(5))
    loaded = core.load_quaternion_map(path)
    np.testing.assert_array_equal(loaded, source)


def test_rejects_color_image(tmp_path: Path) -> None:
    path = tmp_path / "map.png"
    path.write_bytes(b"not a quaternion map")
    with pytest.raises(ValueError, match="does not retain enough orientation information"):
        core.load_quaternion_map(path)


def test_artifact_bundle_with_mocked_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "paper.pt"
    checkpoint.write_bytes(b"trusted-test-checkpoint")
    lr = np.zeros((2, 3, 4), dtype=np.float32)
    lr[..., 0] = 1.0

    def fake_infer(material, checkpoint_path, device, lr_quaternions):
        assert material == "FCC"
        return np.repeat(np.repeat(lr_quaternions, 4, axis=0), 4, axis=1)

    def fake_render(*args, out_png, **kwargs):
        Path(out_png).write_bytes(b"png")
        return out_png

    monkeypatch.setattr(core.MODEL_REGISTRY, "infer", fake_infer)
    monkeypatch.setattr(core, "render_ipf_image", fake_render)
    monkeypatch.setattr(core, "render_input_output_side_by_side", fake_render)

    artifacts = core.run_super_resolution(
        lr,
        "FCC",
        checkpoint,
        tmp_path / "result",
        device="cpu",
    )
    with np.load(artifacts.ebsd_map, allow_pickle=False) as bundle:
        assert bundle["lr_quaternions"].shape == (2, 3, 4)
        assert bundle["sr_quaternions"].shape == (8, 12, 4)
        assert bundle["material"].item() == "FCC"
        assert bundle["symmetry"].item() == "Oh"
    metadata = json.loads(artifacts.metadata.read_text())
    assert metadata["input_shape"] == [2, 3, 4]
    assert metadata["output_shape"] == [8, 12, 4]
    assert metadata["checkpoint_filename"] == "paper.pt"
    assert all(Path(path).exists() for path in artifacts.as_dict().values())


@pytest.mark.parametrize(
    ("input_mode", "plane", "input_shape", "output_shape", "axis_scale", "slice_axis"),
    [
        ("BATCH", "XY", (2, 3, 5, 4), (2, 12, 20, 4), (1, 4, 4), "N"),
        ("VOLUME", "XY", (2, 3, 5, 4), (8, 12, 5, 4), (4, 4, 1), "Z"),
        ("VOLUME", "XZ", (2, 3, 5, 4), (8, 3, 20, 4), (4, 1, 4), "Y"),
        ("VOLUME", "YZ", (2, 3, 5, 4), (2, 12, 20, 4), (1, 4, 4), "X"),
    ],
)
def test_collection_artifacts_all_planes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_mode: str,
    plane: str,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    axis_scale: tuple[int, ...],
    slice_axis: str,
) -> None:
    checkpoint = tmp_path / "paper.pt"
    checkpoint.write_bytes(b"trusted-test-checkpoint")
    data = np.zeros(input_shape, dtype=np.float32)
    data[..., 0] = 1.0

    def fake_infer(material, checkpoint_path, device, lr_quaternions):
        return np.repeat(np.repeat(lr_quaternions, 4, axis=0), 4, axis=1)

    def fake_render(*args, out_png, **kwargs):
        Path(out_png).write_bytes(b"png")
        return out_png

    monkeypatch.setattr(core.MODEL_REGISTRY, "infer", fake_infer)
    monkeypatch.setattr(core, "render_ipf_image", fake_render)
    monkeypatch.setattr(core, "render_input_output_side_by_side", fake_render)

    artifacts = core.run_super_resolution(
        data,
        "HCP",
        checkpoint,
        tmp_path / f"{input_mode.lower()}-{plane.lower()}",
        device="cpu",
        input_mode=input_mode,
        upsampling_plane=plane,
    )
    output = np.load(artifacts.output_sr_quaternions, allow_pickle=False)
    assert output.shape == output_shape
    with np.load(artifacts.ebsd_map, allow_pickle=False) as bundle:
        assert bundle["sr_quaternions"].shape == output_shape
        assert bundle["input_mode"].item() == input_mode
        assert bundle["upsampling_plane"].item() == plane
        assert tuple(bundle["axis_scale"].tolist()) == axis_scale
        assert bundle["slice_axis"].item() == slice_axis
    metadata = json.loads(artifacts.metadata.read_text())
    assert metadata["input_mode"] == input_mode
    assert metadata["upsampling_plane"] == plane
    assert metadata["output_shape"] == list(output_shape)
    assert metadata["axis_scale"] == list(axis_scale)
    assert metadata["preview"]["kind"] == "slice montage"


def test_rejects_non_xy_batch_and_oversized_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = np.zeros((2, 3, 5, 4), dtype=np.float32)
    batch[..., 0] = 1.0
    with pytest.raises(ValueError, match="only supports"):
        core._resolve_geometry(batch, "BATCH", "XZ")

    geometry = core._resolve_geometry(batch, "BATCH", "XY")
    monkeypatch.setenv("SGSRAN_MAX_OUTPUT_BYTES", "100")
    with pytest.raises(ValueError, match="Projected output"):
        core._validate_projected_size(batch, geometry)


def test_render_safe_preview_only_pads_spatial_axes_of_length_four() -> None:
    quaternion_map = np.zeros((4, 4, 4), dtype=np.float32)
    quaternion_map[..., 0] = 1.0
    safe = core._render_safe_preview(quaternion_map)
    assert safe.shape == (5, 5, 4)
    np.testing.assert_array_equal(safe[:4, :4], quaternion_map)

    unchanged = np.zeros((3, 5, 4), dtype=np.float32)
    assert core._render_safe_preview(unchanged) is unchanged

