"""FastAPI interface for SG-SRAN inference."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from sgsran_service import __version__
from sgsran_service.core import (
    INPUT_MODES,
    MATERIALS,
    SUPPORTED_SUFFIXES,
    UPSAMPLING_PLANES,
    normalize_material,
    run_super_resolution_from_file,
    zip_artifacts,
)

app = FastAPI(
    title="SG-SRAN EBSD Super-Resolution",
    version=__version__,
    description="4x4 super-resolution of FCC and HCP quaternion EBSD maps.",
)


@app.get("/healthz")
def healthz() -> dict[str, object]:
    return {
        "status": "ok",
        "service_version": __version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


@app.get("/v1/materials")
def materials() -> dict[str, object]:
    return {
        "materials": {
            name: {
                "crystal": spec.crystal,
                "symmetry": spec.symmetry,
                "checkpoint_env": spec.checkpoint_env,
                "scale": [4, 4],
            }
            for name, spec in MATERIALS.items()
        },
        "input_formats": sorted(SUPPORTED_SUFFIXES),
        "input_modes": list(INPUT_MODES),
        "upsampling_planes": list(UPSAMPLING_PLANES),
        "quaternion_orders": ["wxyz", "xyzw"],
    }


def _api_checkpoint(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    root = Path(os.getenv("SGSRAN_CHECKPOINT_ROOT", "/checkpoints")).resolve()
    candidate = Path(value.strip())
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"checkpoint_path must resolve under {root}") from exc
    return str(candidate)


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    max_bytes = int(os.getenv("SGSRAN_MAX_UPLOAD_BYTES", str(128 * 1024 * 1024)))
    total = 0
    with destination.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Upload exceeds the {max_bytes}-byte limit")
            handle.write(chunk)
    if total == 0:
        raise ValueError("Uploaded file is empty")


@app.post("/v1/super-resolve", response_class=FileResponse)
async def super_resolve(
    file: UploadFile = File(..., description="Quaternion map in .npy or .npz format"),
    material: str = Form(..., description="FCC or HCP"),
    checkpoint_path: str | None = Form(
        None,
        description="Optional path/name under /checkpoints; otherwise use the material environment variable",
    ),
    quaternion_order: str = Form("wxyz"),
    input_mode: str = Form(
        "AUTO",
        description="AUTO/IMAGE/BATCH/VOLUME. Rank-4 data requires BATCH or VOLUME.",
    ),
    upsampling_plane: str = Form(
        "XY",
        description="For VOLUME input, select XY, XZ, or YZ. IMAGE/BATCH use XY.",
    ),
    ref_dir: str = Form("ALL"),
    device: str = Form("auto"),
) -> FileResponse:
    work_dir = Path(tempfile.mkdtemp(prefix="sgsran-", dir=os.getenv("SGSRAN_TMP_DIR", "/tmp")))
    try:
        material_name = normalize_material(material)
        filename = Path(file.filename or "input.npy").name
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError("Input must be a numerical .npy or .npz quaternion map")
        input_path = work_dir / f"input{suffix}"
        await _save_upload(file, input_path)
        selected_checkpoint = _api_checkpoint(checkpoint_path)
        output_dir = work_dir / "artifacts"
        artifacts = await run_in_threadpool(
            run_super_resolution_from_file,
            input_path,
            material_name,
            selected_checkpoint,
            output_dir,
            quaternion_order=quaternion_order,
            input_mode=input_mode,
            upsampling_plane=upsampling_plane,
            device=device,
            ref_dir=ref_dir,
            overwrite=False,
        )
        archive = zip_artifacts(artifacts, work_dir / f"sgsran_{material_name.lower()}_results.zip")
        return FileResponse(
            path=archive,
            media_type="application/zip",
            filename=archive.name,
            background=BackgroundTask(shutil.rmtree, work_dir, ignore_errors=True),
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        await file.close()

