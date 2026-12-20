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

