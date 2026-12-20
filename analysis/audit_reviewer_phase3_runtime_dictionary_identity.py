#!/usr/bin/env python3
"""Record the exact lazy-decoder cache selected by each final checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.prepare_cubochoric_stratified_dictionaries import (  # noqa: E402
    TABLES,
    build_row_archive,
    sha256,
)
from analysis.run_reviewer_phase3_decoder_diagnostics import (  # noqa: E402
    MATERIALS,
    expected_cache_paths,
    normalize_cache_root,
)
from analysis.verify_reviewer_phase3a_clearance import verify_plan_revision  # noqa: E402
from inference.infer_iso_embedding_sr_attn import (  # noqa: E402
    _load_model_from_checkpoint,
    _resolve_checkpoint,
)
from training.config_utils import load_and_prepare_config  # noqa: E402


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def capture_material(spec: dict[str, object], device: torch.device) -> dict[str, object]:
    exp_dir = Path(spec["exp_dir"])
    config_path = exp_dir / "config_new.json"
    cfg = load_and_prepare_config(config_path)
    checkpoint = _resolve_checkpoint(cfg, exp_dir, "best_model.pt").resolve()
    if not config_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Missing final config/checkpoint: {config_path}, {checkpoint}")

    model = _load_model_from_checkpoint(cfg, checkpoint, device=device).eval()
    if model.decoder is not None:
        raise AssertionError("Runtime identity capture unexpectedly constructed a decoder")

    cache_dir = normalize_cache_root(model._decoder_kwargs["table_cache_dir"])
    q_path, feature_path, metadata_path, expected_metadata = expected_cache_paths(model, cache_dir)
    if not all(path.is_file() for path in (q_path, feature_path, metadata_path)):
        raise FileNotFoundError(
            "Runtime-selected production cache is incomplete: "
            f"{q_path}, {feature_path}, {metadata_path}"
        )
    observed_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if observed_metadata != expected_metadata:
        raise AssertionError(f"Runtime table metadata does not match loaded model: {metadata_path}")

    crystal = str(spec["crystal"])
    table_spec = TABLES[crystal]
    q_shape = tuple(np.load(q_path, mmap_mode="r", allow_pickle=False).shape)
    feature_shape = tuple(np.load(feature_path, mmap_mode="r", allow_pickle=False).shape)
    if q_shape != (int(table_spec["rows"]), 4):
        raise AssertionError(f"Unexpected runtime quaternion shape for {crystal}: {q_shape}")
    if feature_shape != (int(table_spec["rows"]), int(table_spec["features"])):
        raise AssertionError(f"Unexpected runtime feature shape for {crystal}: {feature_shape}")

    record = {
        "material_key": str(spec["key"]),
        "crystal": crystal,
        "group": str(spec["symmetry"]),
        "config_path": str(config_path.resolve()),
        "config_sha256": sha256(config_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "cache_dir": str(cache_dir),
        "quaternion_path": str(q_path),
        "feature_path": str(feature_path),
        "metadata_path": str(metadata_path),
        "quaternion_shape": list(q_shape),
        "feature_shape": list(feature_shape),
        "expected_metadata": expected_metadata,
        "observed_metadata": observed_metadata,
        "quaternion_sha256": sha256(q_path),
        "feature_sha256": sha256(feature_path),
        "metadata_sha256": sha256(metadata_path),
    }
    del model
    torch.cuda.empty_cache()
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True, help="runtime identity JSON")
    parser.add_argument("--row-archive", type=Path, required=True)
    parser.add_argument("--row-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan_identity = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite runtime identity: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    started = time.time()
    materials = {str(spec["key"]): capture_material(spec, device) for spec in MATERIALS}
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    payload = {
        "schema_version": 1,
        "plan_revision": plan_identity["revision"],
        "plan_sha256": plan_identity["sha256"],
        "purpose": "Read-only identity of production dictionaries selected by final model configs; decoder construction and inference are not performed.",
        "created_unix_time": started,
        "identity_capture_completed_unix_time": time.time(),
        "gpu_index": args.gpu,
        "gpu_name": torch.cuda.get_device_name(args.gpu),
        "gpu_details_nvidia_smi": gpu,
        "software_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "e3nn": package_version("e3nn"),
            "orix": package_version("orix"),
        },
        "materials": materials,
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "analysis/run_reviewer_phase3_decoder_diagnostics.py",
                ROOT / "analysis/verify_reviewer_phase3a_clearance.py",
                ROOT / "Paper/reviewer_revision_plan.md",
                ROOT / "analysis/prepare_cubochoric_stratified_dictionaries.py",
                ROOT / "inference/infer_iso_embedding_sr_attn.py",
                ROOT / "models/SR_4x4_from_4x1_ocrp_anchorless.py",
                ROOT / "models/local_iso_embedding.py",
                ROOT / "training/config_utils.py",
            )
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    row_manifest = build_row_archive(output, args.row_archive, args.row_manifest)
    payload["row_archive_manifest"] = row_manifest
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
