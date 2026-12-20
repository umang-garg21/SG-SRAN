from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

from bisque import run_module as adapter


def test_bisque_descriptor_preserves_legacy_contract() -> None:
    root = ET.parse(Path(adapter.__file__).with_name("EBSDSR.xml")).getroot()
    inputs = root.find("./tag[@name='inputs']")
    outputs = root.find("./tag[@name='outputs']")
    assert inputs is not None
    assert outputs is not None
    assert inputs.find("./tag[@name='Input Image']") is not None
    assert inputs.find("./tag[@name='Material Type']").get("value") == "HCP"
    assert inputs.find("./tag[@name='Input Mode']").get("value") == "IMAGE"
    assert inputs.find("./tag[@name='Upsampling Plane']").get("value") == "XY"
    plane_values = [
        tag.get("value")
        for tag in inputs.findall("./tag[@name='Upsampling Plane']/template/tag[@name='select']")
    ]
    assert plane_values == ["XY", "XZ", "YZ"]
    assert outputs.find(".//tag[@name='Output Arr']") is not None
    assert outputs.find("./tag[@name='Input Output IPF']") is not None


def test_bisque_adapter_emits_legacy_and_extended_outputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    paths = {
        "output_sr_quaternions": generated / "output_sr_quaternions.npy",
        "comparison_ipf": generated / "comparison_ipf.png",
        "input_lr_ipf": generated / "input_lr_ipf.png",
        "output_sr_ipf": generated / "output_sr_ipf.png",
        "ebsd_map": generated / "ebsd_super_resolution.npz",
        "metadata": generated / "metadata.json",
    }
    for key, path in paths.items():
        path.write_bytes(key.encode("utf-8"))

    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**paths)

    monkeypatch.setattr(adapter, "run_super_resolution_from_file", fake_run)
    input_path = tmp_path / "Ti64_LR.npy"
    input_path.write_bytes(b"input")
    output_dir = tmp_path / "outputs"
    result = adapter.run_module(
        {"Input Image": str(input_path)},
        str(output_dir),
        material="hcp",
        checkpoint="/checkpoints/hcp.pt",
        input_mode="VOLUME",
        upsampling_plane="XZ",
    )

    assert captured["material"] == "HCP"
    assert captured["checkpoint"] == "/checkpoints/hcp.pt"
    assert captured["input_mode"] == "VOLUME"
    assert captured["upsampling_plane"] == "XZ"
    assert Path(result["Output Arr"]).name == "Ti64_SR.npy"
    assert Path(result["Input Output IPF"]).name == "Ti64_LR_SR.png"
    assert set(result) == {
        "Output Arr",
        "Input Output IPF",
        "Input IPF",
        "Output IPF",
        "Result Bundle",
        "Metadata",
    }
    assert all(Path(path).is_file() for path in result.values())

