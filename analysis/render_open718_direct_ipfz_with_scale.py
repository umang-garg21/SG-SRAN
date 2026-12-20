#!/usr/bin/env python3
"""Render the full Open718 quaternion field as a calibrated IPF-Z image."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.scale_bar_style import draw_boxed_scale_bar_pil  # noqa: E402
from utils.quat_ops import format_quaternions, to_scalar_first  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402


INPUT = ROOT / "Paper/Submit_version_Umang/Open_718_Test_hr_x_block_0.npy"
IPFZ_REFERENCE = (
    ROOT
    / "Paper/Submit_version_Umang"
    / "Open_718_Test_hr_x_block_0_ipf_z.png"
)
OUTPUT = (
    ROOT
    / "Paper/Submit_version_Umang/figs"
    / "Open_718_Test_hr_x_block_0_IPFZ_1um_per_pixel.png"
)
METADATA = OUTPUT.with_suffix(".json")
MICRONS_PER_PIXEL = 1.0
DISPLAY_SCALE = 4


def extract_reference_map(path: Path) -> np.ndarray:
    """Extract the map panel from the legacy Open718 IPF-Z image."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    left_panel = rgb[:, : max(1, int(0.50 * rgb.shape[1]))]
    arr = left_panel.astype(np.float32) / 255.0
    saturation = arr.max(axis=-1) - arr.min(axis=-1)
    yy = np.indices(left_panel.shape[:2])[0]
    ys, xs = np.where((saturation > 0.08) & (yy > 80))
    if ys.size == 0:
        raise RuntimeError(f"Could not locate the IPF map in {path}")
    return rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def extract_reference_key(path: Path) -> Image.Image:
    """Extract the cubic IPF-Z key and its crystallographic labels."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    right_panel = rgb[:, int(0.50 * rgb.shape[1]) :]
    nonwhite = np.any(right_panel < 248, axis=-1)
    ys, xs = np.where(nonwhite)
    if ys.size == 0:
        raise RuntimeError(f"Could not locate the IPF key in {path}")

    pad = 12
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(right_panel.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(right_panel.shape[0], int(ys.max()) + 1 + pad)
    return Image.fromarray(right_panel[y0:y1, x0:x1], mode="RGB")


def main() -> int:
    quaternions_xyzw = np.asarray(np.load(INPUT), dtype=np.float32)
    if quaternions_xyzw.ndim != 3 or quaternions_xyzw.shape[-1] != 4:
        raise ValueError(
            f"Expected an HWC quaternion field, received {quaternions_xyzw.shape}"
        )

    symmetry = resolve_symmetry("Oh")
    quaternions_wxyz = to_scalar_first(quaternions_xyzw)
    formatted = format_quaternions(
        quaternions_wxyz,
        normalize=True,
        hemisphere=True,
        reduce_fz=True,
        sym=symmetry,
        to_quat_first=False,
    )
    rgb = np.asarray(render_ipf_rgb(formatted, symmetry, ref_dir="Z"))
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0 + 1e-6:
            rgb = np.clip(rgb, 0.0, 1.0) * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).round().astype(np.uint8)

    reference_validation = None
    if IPFZ_REFERENCE.exists():
        reference = extract_reference_map(IPFZ_REFERENCE)
        rendered = np.asarray(
            Image.fromarray(rgb).resize(
                (reference.shape[1], reference.shape[0]),
                resample=Image.Resampling.NEAREST,
            )
        )
        difference = np.abs(
            rendered.astype(np.int16) - reference.astype(np.int16)
        )
        reference_validation = {
            "reference": str(IPFZ_REFERENCE),
            "mean_absolute_rgb_uint8": float(difference.mean()),
            "median_absolute_rgb_uint8": float(np.median(difference)),
            "p95_absolute_rgb_uint8": float(np.percentile(difference, 95)),
        }

    native_height, native_width = quaternions_xyzw.shape[:2]
    canvas = Image.fromarray(rgb, mode="RGB").resize(
        (native_width * DISPLAY_SCALE, native_height * DISPLAY_SCALE),
        resample=Image.Resampling.NEAREST,
    )

    key_box = None
    if IPFZ_REFERENCE.exists():
        key_width = int(round(0.8 * 0.34 * canvas.width))
        key_height = int(round(0.8 * 0.38 * canvas.height))
        key_padding = max(8, int(round(0.012 * canvas.width)))
        key = extract_reference_key(IPFZ_REFERENCE)
        key.thumbnail(
            (key_width - 2 * key_padding, key_height - 2 * key_padding),
            resample=Image.Resampling.LANCZOS,
        )
        key_panel = Image.new("RGB", (key_width, key_height), color="white")
        key_panel.paste(
            key,
            (
                (key_width - key.width) // 2,
                (key_height - key.height) // 2,
            ),
        )
        key_x = canvas.width - key_width
        canvas.paste(key_panel, (key_x, 0))
        key_box = (key_x, 0, canvas.width, key_height)

    scale_box = draw_boxed_scale_bar_pil(
        canvas,
        (0, 0, canvas.width, canvas.height),
        source_width_px=native_width,
        microns_per_pixel=MICRONS_PER_PIXEL,
        microns=50.0,
        label="50 \u00b5m",
        position="lower right",
        min_box_width_fraction=0.24,
        min_box_height_fraction=0.155,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT)
    METADATA.write_text(
        json.dumps(
            {
                "source": str(INPUT),
                "source_shape_hwc": list(quaternions_xyzw.shape),
                "source_quaternion_layout": "passive scalar-last xyzw",
                "render_quaternion_layout": "passive scalar-first wxyz",
                "crystal_symmetry": "cubic Oh for IPF rendering",
                "reference_direction": "Z",
                "ipfz_reference_validation": reference_validation,
                "microns_per_native_pixel": MICRONS_PER_PIXEL,
                "physical_extent_microns": [
                    native_width * MICRONS_PER_PIXEL,
                    native_height * MICRONS_PER_PIXEL,
                ],
                "display_scale": DISPLAY_SCALE,
                "scale_bar_microns": 50.0,
                "scale_box_xyxy": list(scale_box),
                "ipfz_key_source": (
                    str(IPFZ_REFERENCE) if IPFZ_REFERENCE.exists() else None
                ),
                "ipfz_key_box_xyxy": list(key_box) if key_box is not None else None,
                "output": str(OUTPUT),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {OUTPUT}")
    print(f"Saved {METADATA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
