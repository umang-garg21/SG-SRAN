"""BisQue-facing adapter around the SG-SRAN inference core."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from sgsran_service.core import normalize_material, run_super_resolution_from_file


LEGACY_NAMES = {
    "output": "Ti64_SR.npy",
    "comparison": "Ti64_LR_SR.png",
    "input_ipf": "Ti64_LR.png",
    "output_ipf": "Ti64_SR.png",
    "bundle": "ebsd_super_resolution.npz",
    "metadata": "metadata.json",
}


def run_module(
    input_path_dict: dict[str, str],
    output_folder_path: str,
    *,
    material: str = "HCP",
    checkpoint: str | None = None,
    input_mode: str = "IMAGE",
    upsampling_plane: str = "XY",
) -> dict[str, str]:
    """Run inference and return paths keyed by names declared in EBSDSR.xml."""
    if "Input Image" not in input_path_dict:
        raise ValueError("BisQue input 'Input Image' is required")

    material_name = normalize_material(material)
    output_root = Path(output_folder_path)
    output_root.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_root / "sgsran_artifacts"
    ref_dir = os.getenv("SGSRAN_IPF_REF_DIR", "Z")

    artifacts = run_super_resolution_from_file(
        input_path=input_path_dict["Input Image"],
        material=material_name,
        checkpoint=checkpoint,
        output_dir=artifact_dir,
        quaternion_order=os.getenv("SGSRAN_QUATERNION_ORDER", "wxyz"),
        input_mode=input_mode,
        upsampling_plane=upsampling_plane,
        device=os.getenv("SGSRAN_DEVICE", "auto"),
        ref_dir=ref_dir,
        overwrite=True,
    )

    destinations = {
        "Output Arr": output_root / LEGACY_NAMES["output"],
        "Input Output IPF": output_root / LEGACY_NAMES["comparison"],
        "Input IPF": output_root / LEGACY_NAMES["input_ipf"],
        "Output IPF": output_root / LEGACY_NAMES["output_ipf"],
        "Result Bundle": output_root / LEGACY_NAMES["bundle"],
        "Metadata": output_root / LEGACY_NAMES["metadata"],
    }
    sources = {
        "Output Arr": artifacts.output_sr_quaternions,
        "Input Output IPF": artifacts.comparison_ipf,
        "Input IPF": artifacts.input_lr_ipf,
        "Output IPF": artifacts.output_sr_ipf,
        "Result Bundle": artifacts.ebsd_map,
        "Metadata": artifacts.metadata,
    }
    for key, destination in destinations.items():
        shutil.copy2(sources[key], destination)
    return {key: str(path) for key, path in destinations.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BisQue EBSDSR adapter locally")
    parser.add_argument("--input", required=True)
    parser.add_argument("--material", default="HCP", choices=("FCC", "HCP", "fcc", "hcp"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--input-mode", default="IMAGE", choices=("IMAGE", "BATCH", "VOLUME"))
    parser.add_argument("--upsampling-plane", default="XY", choices=("XY", "XZ", "YZ"))
    parser.add_argument("--output-dir", default="/outputs")
    args = parser.parse_args()
    outputs = run_module(
        {"Input Image": args.input},
        args.output_dir,
        material=args.material,
        checkpoint=args.checkpoint,
        input_mode=args.input_mode,
        upsampling_plane=args.upsampling_plane,
    )
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

