"""Inference, validation, and artifact generation for SG-SRAN."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import threading
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
from sgsran_service import __version__
from utils.config_utils import ConfigNamespace
from utils.symmetry_utils import resolve_symmetry
from visualization.ipf_render import render_ipf_image
from visualization.visualize_sr_results import render_input_output_side_by_side

Material = Literal["FCC", "HCP"]

APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path("/cache/decoder_lookup_tables")
SUPPORTED_SUFFIXES = {".npy", ".npz"}


@dataclass(frozen=True)
class MaterialSpec:
    name: Material
    crystal: str
    symmetry: str
    config_path: Path
    checkpoint_env: str


MATERIALS: dict[Material, MaterialSpec] = {
    "FCC": MaterialSpec(
        name="FCC",
        crystal="fcc",
        symmetry="Oh",
        config_path=APP_ROOT / "configs" / "fcc_paper.json",
        checkpoint_env="SGSRAN_FCC_CHECKPOINT",
    ),
    "HCP": MaterialSpec(
        name="HCP",
        crystal="hcp",
        symmetry="D6h",
        config_path=APP_ROOT / "configs" / "hcp_paper.json",
        checkpoint_env="SGSRAN_HCP_CHECKPOINT",
    ),
}


@dataclass(frozen=True)
class ArtifactPaths:
    input_lr_quaternions: Path
    output_sr_quaternions: Path
    ebsd_map: Path
    input_lr_ipf: Path
    output_sr_ipf: Path
    comparison_ipf: Path
    metadata: Path

    def as_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


def normalize_material(value: str) -> Material:
    material = str(value).strip().upper()
    aliases = {
        "CUBIC": "FCC",
        "OH": "FCC",
        "M-3M": "FCC",
        "HEX": "HCP",
        "HEXAGONAL": "HCP",
        "D6H": "HCP",
        "6/MMM": "HCP",
    }
    material = aliases.get(material, material)
    if material not in MATERIALS:
        raise ValueError(f"Unsupported material {value!r}; expected FCC or HCP")
    return material  # type: ignore[return-value]


def resolve_device(value: str = "auto") -> torch.device:
    requested = str(value).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available")
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {device.index} does not exist; found {torch.cuda.device_count()} device(s)"
            )
        return device
    raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:<index>'")


def resolve_checkpoint(material: str, checkpoint: str | Path | None) -> Path:
    spec = MATERIALS[normalize_material(material)]
    raw_path = str(checkpoint).strip() if checkpoint is not None else os.getenv(spec.checkpoint_env, "").strip()
    if not raw_path:
        raise ValueError(
            f"No {spec.name} checkpoint supplied. Pass --checkpoint or set {spec.checkpoint_env}."
        )
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _pick_npz_array(archive: np.lib.npyio.NpzFile) -> np.ndarray:
    for key in ("quaternions", "lr_quaternions", "input", "arr_0"):
        if key in archive.files:
            return np.asarray(archive[key])
    if len(archive.files) == 1:
        return np.asarray(archive[archive.files[0]])
    raise ValueError(
        "NPZ contains multiple arrays and no recognized quaternion key. "
        "Use one of: quaternions, lr_quaternions, input, arr_0."
    )


def load_quaternion_map(path: str | Path, quaternion_order: str = "wxyz") -> np.ndarray:
    """Load a scalar-first, spatial-last quaternion map as float32 H x W x 4."""
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported input format {suffix!r}. Supply a numerical .npy or .npz quaternion map; "
            "an RGB/IPF PNG does not retain enough orientation information for this model."
        )
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if suffix == ".npy":
        array = np.load(input_path, allow_pickle=False)
    else:
        with np.load(input_path, allow_pickle=False) as archive:
            array = _pick_npz_array(archive)
    return normalize_quaternion_map(array, quaternion_order=quaternion_order)


def normalize_quaternion_map(array: np.ndarray, quaternion_order: str = "wxyz") -> np.ndarray:
    q = np.asarray(array)
    if q.ndim == 4 and q.shape[0] == 1:
        q = q[0]
    if q.ndim != 3:
        raise ValueError(f"Expected a rank-3 quaternion map, got shape {q.shape}")
    if q.shape[-1] == 4:
        pass
    elif q.shape[0] == 4:
        q = np.moveaxis(q, 0, -1)
    else:
        raise ValueError(f"Expected shape (H,W,4) or (4,H,W), got {q.shape}")
    if q.shape[0] < 1 or q.shape[1] < 1:
        raise ValueError(f"Quaternion map has an empty spatial dimension: {q.shape}")

    order = str(quaternion_order).strip().lower()
    if order == "xyzw":
        q = q[..., (3, 0, 1, 2)]
    elif order != "wxyz":
        raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'")

    q = np.ascontiguousarray(q, dtype=np.float32)
    if not np.isfinite(q).all():
        raise ValueError("Quaternion map contains NaN or infinite values")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        bad = int(np.count_nonzero(norms[..., 0] < 1e-8))
        raise ValueError(f"Quaternion map contains {bad} zero-length quaternion(s)")
    q = q / norms
    q[q[..., 0] < 0.0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float32)


def _load_config(spec: MaterialSpec) -> ConfigNamespace:
    config = json.loads(spec.config_path.read_text(encoding="utf-8"))
    config["decoder_table_cache_dir"] = os.getenv(
        "SGSRAN_CACHE_DIR", str(DEFAULT_CACHE_DIR)
    )
    cache_dir = Path(config["decoder_table_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    return ConfigNamespace(config)


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Strict-load and reuse paper models; serialize decoder execution safely."""

    def __init__(self) -> None:
        self._models: dict[tuple[Any, ...], tuple[torch.nn.Module, ConfigNamespace]] = {}
        self._lock = threading.RLock()

    def get(
        self,
        material: str,
        checkpoint: Path,
        device: torch.device,
    ) -> tuple[torch.nn.Module, ConfigNamespace]:
        spec = MATERIALS[normalize_material(material)]
        stat = checkpoint.stat()
        key = (
            spec.name,
            str(checkpoint),
            int(stat.st_size),
            int(stat.st_mtime_ns),
            str(device),
        )
        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                return cached
            cfg = _load_config(spec)
            model = _load_model_from_checkpoint(cfg, checkpoint, device)
            self._models[key] = (model, cfg)
            return model, cfg

    def infer(
        self,
        material: str,
        checkpoint: Path,
        device: torch.device,
        lr_quaternions: np.ndarray,
    ) -> np.ndarray:
        with self._lock:
            model, cfg = self.get(material, checkpoint, device)
            height, width = int(lr_quaternions.shape[0]), int(lr_quaternions.shape[1])
            lr_flat = torch.from_numpy(lr_quaternions.reshape(-1, 4)).to(
                device=device, dtype=torch.float32
            )
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = bool(getattr(cfg, "allow_tf32", True))
                torch.backends.cudnn.benchmark = bool(getattr(cfg, "cudnn_benchmark", True))

            # The optimizing dictionary decoder performs a gradient-based solve.
            with torch.enable_grad():
                sr_flat = model.forward_sr(
                    lr_flat,
                    lr_shape=(height, width),
                    normalize_input=True,
                )

            factor = tuple(int(v) for v in getattr(cfg, "upsample_factor", (4, 4)))
            expected_shape = (height * factor[0], width * factor[1], 4)
            if int(sr_flat.numel()) != int(np.prod(expected_shape)):
                raise RuntimeError(
                    f"Model returned {sr_flat.numel()} values; expected {np.prod(expected_shape)} "
                    f"for output shape {expected_shape}"
                )
            sr = sr_flat.detach().cpu().reshape(expected_shape).numpy()
            return normalize_quaternion_map(sr, quaternion_order="wxyz")


MODEL_REGISTRY = ModelRegistry()
RENDER_LOCK = threading.RLock()


def _artifact_paths(output_dir: Path) -> ArtifactPaths:
    return ArtifactPaths(
        input_lr_quaternions=output_dir / "input_lr_quaternions.npy",
        output_sr_quaternions=output_dir / "output_sr_quaternions.npy",
        ebsd_map=output_dir / "ebsd_super_resolution.npz",
        input_lr_ipf=output_dir / "input_lr_ipf.png",
        output_sr_ipf=output_dir / "output_sr_ipf.png",
        comparison_ipf=output_dir / "comparison_ipf.png",
        metadata=output_dir / "metadata.json",
    )


def run_super_resolution(
    lr_quaternions: np.ndarray,
    material: str,
    checkpoint: str | Path | None,
    output_dir: str | Path,
    *,
    device: str = "auto",
    ref_dir: str = "ALL",
    source_name: str | None = None,
    overwrite: bool = False,
) -> ArtifactPaths:
    material_name = normalize_material(material)
    spec = MATERIALS[material_name]
    checkpoint_path = resolve_checkpoint(material_name, checkpoint)
    torch_device = resolve_device(device)
    lr = normalize_quaternion_map(lr_quaternions, quaternion_order="wxyz")

    reference = str(ref_dir).strip().upper()
    if reference not in {"X", "Y", "Z", "ALL"}:
        raise ValueError("ref_dir must be X, Y, Z, or ALL")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = _artifact_paths(destination)
    existing = [Path(path) for path in asdict(artifacts).values() if Path(path).exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"Output already exists ({names}); pass overwrite=True to replace it")

    sr = MODEL_REGISTRY.infer(material_name, checkpoint_path, torch_device, lr)
    symmetry = resolve_symmetry(spec.symmetry)

    np.save(artifacts.input_lr_quaternions, lr, allow_pickle=False)
    np.save(artifacts.output_sr_quaternions, sr, allow_pickle=False)
    np.savez_compressed(
        artifacts.ebsd_map,
        lr_quaternions=lr,
        sr_quaternions=sr,
        material=np.asarray(material_name),
        crystal=np.asarray(spec.crystal),
        symmetry=np.asarray(spec.symmetry),
        quaternion_order=np.asarray("wxyz"),
        scale=np.asarray((4, 4), dtype=np.int16),
    )

    # Matplotlib/orix plotting uses process-global state and must not render two
    # requests concurrently inside the single-worker service process.
    with RENDER_LOCK:
        render_ipf_image(
            lr,
            symmetry,
            out_png=str(artifacts.input_lr_ipf),
            ref_dir=reference,
            include_key=True,
            overwrite=True,
            format_input=True,
        )
        render_ipf_image(
            sr,
            symmetry,
            out_png=str(artifacts.output_sr_ipf),
            ref_dir=reference,
            include_key=True,
            overwrite=True,
            format_input=True,
        )
        render_input_output_side_by_side(
            input_q_arr=lr,
            output_q_arr=sr,
            sym_class=symmetry,
            out_png=str(artifacts.comparison_ipf),
            ref_dir=reference,
            include_key=True,
            overwrite=True,
            format_input=True,
            dpi=200,
        )

    metadata = {
        "service": "sgsran-ebsd",
        "service_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": source_name,
        "material": material_name,
        "crystal": spec.crystal,
        "symmetry": spec.symmetry,
        "quaternion_order": "wxyz",
        "scale": [4, 4],
        "input_shape": list(lr.shape),
        "output_shape": list(sr.shape),
        "device": str(torch_device),
        "checkpoint_filename": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_filename": spec.config_path.name,
        "ipf_reference_direction": reference,
        "versions": {
            "python_runtime": os.sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "e3nn": importlib.metadata.version("e3nn"),
            "orix": importlib.metadata.version("orix"),
        },
        "artifacts": {key: Path(value).name for key, value in artifacts.as_dict().items()},
    }
    artifacts.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return artifacts


def run_super_resolution_from_file(
    input_path: str | Path,
    material: str,
    checkpoint: str | Path | None,
    output_dir: str | Path,
    *,
    quaternion_order: str = "wxyz",
    device: str = "auto",
    ref_dir: str = "ALL",
    overwrite: bool = False,
) -> ArtifactPaths:
    path = Path(input_path)
    lr = load_quaternion_map(path, quaternion_order=quaternion_order)
    return run_super_resolution(
        lr,
        material,
        checkpoint,
        output_dir,
        device=device,
        ref_dir=ref_dir,
        source_name=path.name,
        overwrite=overwrite,
    )


def zip_artifacts(artifacts: ArtifactPaths, archive_path: str | Path) -> Path:
    destination = Path(archive_path)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (Path(value) for value in asdict(artifacts).values()):
            archive.write(path, arcname=path.name)
    return destination
