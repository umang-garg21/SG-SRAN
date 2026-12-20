#!/usr/bin/env python3
"""Apply boxed physical scale bars to composite manuscript figures.

The standard Matplotlib renderers use :mod:`analysis.scale_bar_style` directly.
This postprocessor covers composites whose final layouts are assembled as PNGs.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.scale_bar_style import draw_boxed_scale_bar_pil  # noqa: E402


PAPER_DIR = Path(
    os.environ.get("QSR_PAPER_DIR", ROOT / "Paper/Submit_version_Umang")
).resolve()
FIG_DIR = PAPER_DIR / "figs"
EVAL_DIR = PAPER_DIR / "evals"


def _backup(path: Path) -> Path:
    backup = path.with_suffix(".before_boxed_scale_bars.png")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def _scaled_box(
    box: tuple[int, int, int, int],
    *,
    reference_size: tuple[int, int],
    actual_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    sx = actual_size[0] / reference_size[0]
    sy = actual_size[1] / reference_size[1]
    return (
        int(round(box[0] * sx)),
        int(round(box[1] * sy)),
        int(round(box[2] * sx)),
        int(round(box[3] * sy)),
    )


def _restore_normalized_pane_region(
    canvas: Image.Image,
    *,
    target_pane: tuple[int, int, int, int],
    reference_pane: tuple[int, int, int, int],
    normalized_region: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Restore a small annotated target region from its aligned clean neighbor."""

    def region_box(
        pane: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = pane
        pane_w = x1 - x0
        pane_h = y1 - y0
        rx0, ry0, rx1, ry1 = normalized_region
        return (
            x0 + int(round(rx0 * pane_w)),
            y0 + int(round(ry0 * pane_h)),
            x0 + int(round(rx1 * pane_w)),
            y0 + int(round(ry1 * pane_h)),
        )

    target_box = region_box(target_pane)
    source_box = region_box(reference_pane)
    clean_patch = canvas.crop(source_box)
    target_size = (target_box[2] - target_box[0], target_box[3] - target_box[1])
    if clean_patch.size != target_size:
        clean_patch = clean_patch.resize(target_size, resample=Image.Resampling.NEAREST)
    canvas.paste(clean_patch, target_box[:2])
    return target_box


def patch_challenge_figure(records: list[dict[str, object]]) -> None:
    path = FIG_DIR / "SR_issue_illustrated.png"
    baseline = _backup(path)
    canvas = Image.open(baseline).convert("RGBA")
    pane = _scaled_box(
        (1230, 133, 2123, 813),
        reference_size=(4138, 2053),
        actual_size=canvas.size,
    )
    box = draw_boxed_scale_bar_pil(
        canvas,
        pane,
        source_width_px=390,
        microns_per_pixel=1.0,
        margin_y_fraction=0.17,
    )
    canvas.save(path)
    records.append({"figure": str(path), "pane": pane, "scale_box": box, "scale": "50 um"})


def patch_ebsd_overview(records: list[dict[str, object]]) -> None:
    path = FIG_DIR / "EBSD_pipeline.png"
    baseline = _backup(path)
    canvas = Image.open(baseline).convert("RGBA")
    pane = _scaled_box(
        (4741, 1052, 6877, 2690),
        reference_size=(6888, 3029),
        actual_size=canvas.size,
    )
    box = draw_boxed_scale_bar_pil(
        canvas,
        pane,
        source_width_px=390,
        microns_per_pixel=1.0,
    )
    canvas.save(path)
    records.append({"figure": str(path), "pane": pane, "scale_box": box, "scale": "50 um"})


def patch_reconstruction_composite(records: list[dict[str, object]]) -> None:
    path = FIG_DIR / "Combined_figure_encoder_decoder.png"
    baseline = _backup(path)
    canvas = Image.open(baseline).convert("RGBA")
    reference_size = (4308, 2562)
    in718_pane = _scaled_box(
        (318, 1492, 1084, 2517),
        reference_size=reference_size,
        actual_size=canvas.size,
    )
    ti64_pane = _scaled_box(
        (2053, 1492, 2815, 2517),
        reference_size=reference_size,
        actual_size=canvas.size,
    )
    in718_reconstruction_pane = _scaled_box(
        (1149, 1492, 1917, 2517),
        reference_size=reference_size,
        actual_size=canvas.size,
    )
    ti64_reconstruction_pane = _scaled_box(
        (2853, 1492, 3620, 2517),
        reference_size=reference_size,
        actual_size=canvas.size,
    )

    # The untouched source has legacy centered scales in the two input maps.
    # Restore only those small footprints from the aligned reconstruction maps;
    # this leaves the original labels and dimension arrows wholly untouched.
    in718_restored_region = _restore_normalized_pane_region(
        canvas,
        target_pane=in718_pane,
        reference_pane=in718_reconstruction_pane,
        normalized_region=(0.25, 0.69, 0.75, 0.94),
    )
    ti64_restored_region = _restore_normalized_pane_region(
        canvas,
        target_pane=ti64_pane,
        reference_pane=ti64_reconstruction_pane,
        normalized_region=(0.10, 0.69, 0.90, 0.94),
    )

    in718_source_width = 390
    ti64_source_width = 132
    in718_box = draw_boxed_scale_bar_pil(
        canvas,
        in718_pane,
        source_width_px=in718_source_width,
        microns_per_pixel=1.0,
        position="lower right",
    )
    ti64_box = draw_boxed_scale_bar_pil(
        canvas,
        ti64_pane,
        source_width_px=ti64_source_width,
        microns_per_pixel=0.6,
        position="lower right",
    )
    canvas.save(path)
    records.extend(
        [
            {
                "figure": str(path),
                "material": "IN718",
                "pane": in718_pane,
                "scale_box": in718_box,
                "restored_legacy_scale_region": in718_restored_region,
                "source_width_px": in718_source_width,
                "microns_per_pixel": 1.0,
                "source": "untouched pre-scale composite",
            },
            {
                "figure": str(path),
                "material": "Ti64",
                "pane": ti64_pane,
                "scale_box": ti64_box,
                "restored_legacy_scale_region": ti64_restored_region,
                "source_width_px": ti64_source_width,
                "microns_per_pixel": 0.6,
                "source": "untouched pre-scale composite",
            },
        ]
    )


def main() -> int:
    records: list[dict[str, object]] = []
    patch_challenge_figure(records)
    patch_ebsd_overview(records)
    patch_reconstruction_composite(records)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    metadata = EVAL_DIR / "boxed_physical_scale_bars.json"
    metadata.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Wrote boxed physical scale bars to {len(records)} calibrated panels")
    print(f"Wrote {metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
