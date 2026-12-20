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
InputMode = Literal["IMAGE", "BATCH", "VOLUME"]
UpsamplingPlane = Literal["XY", "XZ", "YZ"]

APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path("/cache/decoder_lookup_tables")
SUPPORTED_SUFFIXES = {".npy", ".npz"}
INPUT_MODES = ("AUTO", "IMAGE", "BATCH", "VOLUME")
UPSAMPLING_PLANES = ("XY", "XZ", "YZ")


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


def normalize_input_mode(value: str, *, ndim: int | None = None) -> InputMode:
    mode = str(value or "AUTO").strip().upper()
    aliases = {
        "2D": "IMAGE",
        "SINGLE": "IMAGE",
        "STACK": "BATCH",
        "MULTI": "BATCH",
        "3D": "VOLUME",
        "XYZ": "VOLUME",
    }
    mode = aliases.get(mode, mode)
    if mode == "AUTO":
        if ndim == 3:
            return "IMAGE"
        if ndim == 4:
            raise ValueError(
                "Rank-4 quaternion data is ambiguous: choose input_mode=BATCH for "
                "(N,H,W,4) or input_mode=VOLUME for (X,Y,Z,4)"
            )
        raise ValueError(f"AUTO input mode only supports rank-3 or rank-4 data, got rank {ndim}")
    if mode not in {"IMAGE", "BATCH", "VOLUME"}:
        raise ValueError("input_mode must be AUTO, IMAGE, BATCH, or VOLUME")
    return mode  # type: ignore[return-value]


def normalize_upsampling_plane(value: str) -> UpsamplingPlane:
    plane = str(value or "XY").strip().upper().replace("-", "").replace("_", "")
    if plane not in UPSAMPLING_PLANES:
        raise ValueError("upsampling_plane must be XY, XZ, or YZ")
    return plane  # type: ignore[return-value]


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


def _load_quaternion_array(path: str | Path) -> np.ndarray:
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
    return np.asarray(array)


def load_quaternion_data(
    path: str | Path,
    quaternion_order: str = "wxyz",
    *,
    input_mode: str = "AUTO",
) -> tuple[np.ndarray, InputMode]:
    """Load normalized image, batch, or XYZ-volume quaternion data."""
    array = _load_quaternion_array(path)
    mode = normalize_input_mode(input_mode, ndim=array.ndim)
    return (
        normalize_quaternion_data(
            array,
            quaternion_order=quaternion_order,
            input_mode=mode,
        ),
        mode,
    )


def load_quaternion_map(path: str | Path, quaternion_order: str = "wxyz") -> np.ndarray:
    """Load a scalar-first, spatial-last 2D quaternion map as float32 H x W x 4."""
    array = _load_quaternion_array(path)
    return normalize_quaternion_map(array, quaternion_order=quaternion_order)


def normalize_quaternion_map(array: np.ndarray, quaternion_order: str = "wxyz") -> np.ndarray:
    return normalize_quaternion_data(
        array,
        quaternion_order=quaternion_order,
        input_mode="IMAGE",
    )


def normalize_quaternion_data(
    array: np.ndarray,
    quaternion_order: str = "wxyz",
    *,
    input_mode: str = "AUTO",
) -> np.ndarray:
    q = np.asarray(array)
    mode = normalize_input_mode(input_mode, ndim=q.ndim)
    expected_rank = 3 if mode == "IMAGE" else 4
    if q.ndim != expected_rank:
        raise ValueError(
            f"{mode} input requires rank {expected_rank}, got shape {q.shape}"
        )

    if q.shape[-1] == 4:
        pass
    elif mode == "IMAGE" and q.shape[0] == 4:
        q = np.moveaxis(q, 0, -1)
    elif mode == "BATCH" and q.shape[1] == 4:
        q = np.moveaxis(q, 1, -1)
    elif mode == "VOLUME" and q.shape[0] == 4:
        q = np.moveaxis(q, 0, -1)
    else:
        expected = {
            "IMAGE": "(H,W,4) or (4,H,W)",
            "BATCH": "(N,H,W,4) or (N,4,H,W)",
            "VOLUME": "(X,Y,Z,4) or (4,X,Y,Z)",
        }[mode]
        raise ValueError(f"{mode} input requires shape {expected}, got {q.shape}")
    if any(int(size) < 1 for size in q.shape[:-1]):
        raise ValueError(f"Quaternion data has an empty dimension: {q.shape}")

    order = str(quaternion_order).strip().lower()
    if order == "xyzw":
        q = q[..., (3, 0, 1, 2)]
    elif order != "wxyz":
        raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'")

    q = np.ascontiguousarray(q, dtype=np.float32)
    if not np.isfinite(q).all():
        raise ValueError("Quaternion data contains NaN or infinite values")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        bad = int(np.count_nonzero(norms[..., 0] < 1e-8))
        raise ValueError(f"Quaternion data contains {bad} zero-length quaternion(s)")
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


@dataclass(frozen=True)
class InferenceGeometry:
    input_mode: InputMode
    upsampling_plane: UpsamplingPlane
    output_shape: tuple[int, ...]
    axis_scale: tuple[int, ...]
    plane_axes: tuple[str, str]
    slice_axis: str | None
    slice_count: int


def _resolve_geometry(
    data: np.ndarray,
    input_mode: str,
    upsampling_plane: str,
    *,
    factor: tuple[int, int] = (4, 4),
) -> InferenceGeometry:
    mode = normalize_input_mode(input_mode, ndim=data.ndim)
    plane = normalize_upsampling_plane(upsampling_plane)
    fy, fx = (int(factor[0]), int(factor[1]))
    if fy < 1 or fx < 1:
        raise ValueError(f"Invalid upsampling factor {factor}")

    if mode == "IMAGE":
        if plane != "XY":
            raise ValueError("IMAGE input is a 2D map and only supports upsampling_plane=XY")
        h, w, _ = data.shape
        return InferenceGeometry(mode, plane, (h * fy, w * fx, 4), (fy, fx), ("H", "W"), None, 1)

    if mode == "BATCH":
        if plane != "XY":
            raise ValueError("BATCH input contains independent 2D maps and only supports upsampling_plane=XY")
        count, h, w, _ = data.shape
        return InferenceGeometry(
            mode, plane, (count, h * fy, w * fx, 4), (1, fy, fx), ("H", "W"), "N", count
        )

    x, y, z, _ = data.shape
    if plane == "XY":
        return InferenceGeometry(
            mode, plane, (x * fy, y * fx, z, 4), (fy, fx, 1), ("X", "Y"), "Z", z
        )
    if plane == "XZ":
        return InferenceGeometry(
            mode, plane, (x * fy, y, z * fx, 4), (fy, 1, fx), ("X", "Z"), "Y", y
        )
    return InferenceGeometry(
        mode, plane, (x, y * fy, z * fx, 4), (1, fy, fx), ("Y", "Z"), "X", x
    )


def _extract_plane(data: np.ndarray, geometry: InferenceGeometry, index: int) -> np.ndarray:
    if geometry.input_mode == "IMAGE":
        return data
    if geometry.input_mode == "BATCH":
        return data[index]
    if geometry.upsampling_plane == "XY":
        return data[:, :, index, :]
    if geometry.upsampling_plane == "XZ":
        return data[:, index, :, :]
    return data[index, :, :, :]


def _assign_plane(
    destination: np.ndarray,
    geometry: InferenceGeometry,
    index: int,
    plane: np.ndarray,
) -> None:
    if geometry.input_mode == "IMAGE":
        destination[...] = plane
    elif geometry.input_mode == "BATCH":
        destination[index, ...] = plane
    elif geometry.upsampling_plane == "XY":
        destination[:, :, index, :] = plane
    elif geometry.upsampling_plane == "XZ":
        destination[:, index, :, :] = plane
    else:
        destination[index, :, :, :] = plane


def _env_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_projected_size(data: np.ndarray, geometry: InferenceGeometry) -> int:
    output_bytes = int(np.prod(geometry.output_shape, dtype=np.int64)) * np.dtype(np.float32).itemsize
    max_output_bytes = _env_positive_int("SGSRAN_MAX_OUTPUT_BYTES", 8 * 1024**3)
    if output_bytes > max_output_bytes:
        raise ValueError(
            f"Projected output is {output_bytes / 1024**3:.2f} GiB for shape "
            f"{geometry.output_shape}, exceeding SGSRAN_MAX_OUTPUT_BYTES="
            f"{max_output_bytes / 1024**3:.2f} GiB"
        )

    first_plane = _extract_plane(data, geometry, 0)
    plane_pixels = int(np.prod(first_plane.shape[:2], dtype=np.int64))
    max_plane_pixels = _env_positive_int("SGSRAN_MAX_PLANE_PIXELS", 16_777_216)
    if plane_pixels > max_plane_pixels:
        raise ValueError(
            f"One {geometry.upsampling_plane} plane contains {plane_pixels:,} pixels, "
            f"exceeding SGSRAN_MAX_PLANE_PIXELS={max_plane_pixels:,}. "
            "Reduce the plane size or raise the limit on a worker with sufficient GPU memory."
        )
    return output_bytes


def _preview_indices(slice_count: int) -> list[int]:
    max_slices = _env_positive_int("SGSRAN_MAX_PREVIEW_SLICES", 64)
    if slice_count <= max_slices:
        return list(range(slice_count))
    return np.linspace(0, slice_count - 1, num=max_slices, dtype=np.int64).tolist()


def _downsample_quaternion_plane(plane: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = plane.shape[:2]
    scale = max(height / max_edge, width / max_edge, 1.0)
    out_h = max(1, int(round(height / scale)))
    out_w = max(1, int(round(width / scale)))
    rows = np.linspace(0, height - 1, num=out_h, dtype=np.int64)
    cols = np.linspace(0, width - 1, num=out_w, dtype=np.int64)
    return np.ascontiguousarray(plane[rows[:, None], cols[None, :], :])


def _preview_montage(
    data: np.ndarray,
    geometry: InferenceGeometry,
    *,
    indices: list[int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    selected = _preview_indices(geometry.slice_count) if indices is None else indices
    max_edge = _env_positive_int("SGSRAN_PREVIEW_TILE_EDGE", 192)
    planes = [
        _downsample_quaternion_plane(_extract_plane(data, geometry, index), max_edge)
        for index in selected
    ]
    tile_h = max(int(plane.shape[0]) for plane in planes)
    tile_w = max(int(plane.shape[1]) for plane in planes)
    columns = max(1, int(np.ceil(np.sqrt(len(planes)))))
    rows = int(np.ceil(len(planes) / columns))
    gap = 2
    montage = np.zeros(
        (rows * tile_h + (rows - 1) * gap, columns * tile_w + (columns - 1) * gap, 4),
        dtype=np.float32,
    )
    montage[..., 0] = 1.0
    for position, plane in enumerate(planes):
        row, column = divmod(position, columns)
        top = row * (tile_h + gap)
        left = column * (tile_w + gap)
        montage[top : top + plane.shape[0], left : left + plane.shape[1], :] = plane
    return montage, selected


def _render_safe_preview(preview: np.ndarray) -> np.ndarray:
    """Avoid a legacy renderer ambiguity when a spatial axis is also length four.

    The visualization helpers auto-detect the quaternion axis by looking for a
    dimension of length four.  Our public array contract is always H x W x 4,
    but a 4-pixel-high or 4-pixel-wide preview would otherwise look ambiguous.
    Duplicate one edge row/column for rendering only; numerical artifacts are
    never padded or modified.
    """
    pad_height = 1 if int(preview.shape[0]) == 4 else 0
    pad_width = 1 if int(preview.shape[1]) == 4 else 0
    if not pad_height and not pad_width:
        return preview
    return np.pad(
        preview,
        ((0, pad_height), (0, pad_width), (0, 0)),
        mode="edge",
    )


def _infer_collection(
    data: np.ndarray,
    geometry: InferenceGeometry,
    material: str,
    checkpoint: Path,
    device: torch.device,
    output_path: Path,
) -> np.memmap:
    _validate_projected_size(data, geometry)
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=geometry.output_shape,
    )
    try:
        for index in range(geometry.slice_count):
            input_plane = np.ascontiguousarray(_extract_plane(data, geometry, index))
            try:
                output_plane = MODEL_REGISTRY.infer(
                    material,
                    checkpoint,
                    device,
                    input_plane,
                )
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory on {geometry.upsampling_plane} slice "
                    f"{index + 1}/{geometry.slice_count} with shape {input_plane.shape}. "
                    "Use a GPU with more memory or reduce the in-plane dimensions."
                ) from exc
            _assign_plane(output, geometry, index, output_plane)
        output.flush()
        return output
    except Exception:
        del output
        output_path.unlink(missing_ok=True)
        raise


def run_super_resolution(
    lr_quaternions: np.ndarray,
    material: str,
    checkpoint: str | Path | None,
    output_dir: str | Path,
    *,
    device: str = "auto",
    ref_dir: str = "ALL",
    source_name: str | None = None,
    input_mode: str = "IMAGE",
    upsampling_plane: str = "XY",
    overwrite: bool = False,
) -> ArtifactPaths:
    material_name = normalize_material(material)
    spec = MATERIALS[material_name]
    checkpoint_path = resolve_checkpoint(material_name, checkpoint)
    torch_device = resolve_device(device)
    mode = normalize_input_mode(input_mode, ndim=np.asarray(lr_quaternions).ndim)
    lr = normalize_quaternion_data(
        lr_quaternions,
        quaternion_order="wxyz",
        input_mode=mode,
    )
    geometry = _resolve_geometry(lr, mode, upsampling_plane)
    projected_output_bytes = _validate_projected_size(lr, geometry)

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

    sr = _infer_collection(
        lr,
        geometry,
        material_name,
        checkpoint_path,
        torch_device,
        artifacts.output_sr_quaternions,
    )
    symmetry = resolve_symmetry(spec.symmetry)

    np.save(artifacts.input_lr_quaternions, lr, allow_pickle=False)
    np.savez_compressed(
        artifacts.ebsd_map,
        lr_quaternions=lr,
        sr_quaternions=sr,
        material=np.asarray(material_name),
        crystal=np.asarray(spec.crystal),
        symmetry=np.asarray(spec.symmetry),
        quaternion_order=np.asarray("wxyz"),
        scale=np.asarray((4, 4), dtype=np.int16),
        input_mode=np.asarray(geometry.input_mode),
        upsampling_plane=np.asarray(geometry.upsampling_plane),
        axis_scale=np.asarray(geometry.axis_scale, dtype=np.int16),
        plane_axes=np.asarray(geometry.plane_axes),
        slice_axis=np.asarray(geometry.slice_axis or ""),
    )

    if geometry.input_mode == "IMAGE":
        input_preview = lr
        output_preview = sr
        preview_indices = [0]
    else:
        input_preview, preview_indices = _preview_montage(lr, geometry)
        output_preview, _ = _preview_montage(sr, geometry, indices=preview_indices)

    input_preview = _render_safe_preview(input_preview)
    output_preview = _render_safe_preview(output_preview)

    # Matplotlib/orix plotting uses process-global state and must not render two
    # requests concurrently inside the single-worker service process.
    with RENDER_LOCK:
        render_ipf_image(
            input_preview,
            symmetry,
            out_png=str(artifacts.input_lr_ipf),
            ref_dir=reference,
            include_key=True,
            overwrite=True,
            format_input=True,
        )
        render_ipf_image(
            output_preview,
            symmetry,
            out_png=str(artifacts.output_sr_ipf),
            ref_dir=reference,
            include_key=True,
            overwrite=True,
            format_input=True,
        )
        render_input_output_side_by_side(
            input_q_arr=input_preview,
            output_q_arr=output_preview,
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
        "input_mode": geometry.input_mode,
        "upsampling_plane": geometry.upsampling_plane,
        "axis_scale": list(geometry.axis_scale),
        "plane_axes": list(geometry.plane_axes),
        "slice_axis": geometry.slice_axis,
        "slice_count": geometry.slice_count,
        "input_shape": list(lr.shape),
        "output_shape": list(sr.shape),
        "projected_output_bytes": projected_output_bytes,
        "device": str(torch_device),
        "checkpoint_filename": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_filename": spec.config_path.name,
        "ipf_reference_direction": reference,
        "preview": {
            "kind": "single image" if geometry.input_mode == "IMAGE" else "slice montage",
            "slice_indices": preview_indices,
            "max_slices": _env_positive_int("SGSRAN_MAX_PREVIEW_SLICES", 64),
            "tile_edge": _env_positive_int("SGSRAN_PREVIEW_TILE_EDGE", 192),
        },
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
    input_mode: str = "AUTO",
    upsampling_plane: str = "XY",
    device: str = "auto",
    ref_dir: str = "ALL",
    overwrite: bool = False,
) -> ArtifactPaths:
    path = Path(input_path)
    lr, resolved_mode = load_quaternion_data(
        path,
        quaternion_order=quaternion_order,
        input_mode=input_mode,
    )
    return run_super_resolution(
        lr,
        material,
        checkpoint,
        output_dir,
        device=device,
        ref_dir=ref_dir,
        source_name=path.name,
        input_mode=resolved_mode,
        upsampling_plane=upsampling_plane,
        overwrite=overwrite,
    )


def zip_artifacts(artifacts: ArtifactPaths, archive_path: str | Path) -> Path:
    destination = Path(archive_path)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (Path(value) for value in asdict(artifacts).values()):
            archive.write(path, arcname=path.name)
    return destination
