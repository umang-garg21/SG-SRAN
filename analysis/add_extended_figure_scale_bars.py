#!/usr/bin/env python3
"""Add physical scale bars to already-rendered Extended Data figure PNGs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
LABEL = "50 \u00b5m"
MICRONS = 50.0


def _font(size: int) -> ImageFont.ImageFont:
    if FONT_PATH.exists():
        return ImageFont.truetype(str(FONT_PATH), size=size)
    return ImageFont.load_default()


def draw_scale_bar(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    source_width_px: int,
    microns_per_pixel: float,
) -> None:
    pane_w, pane_h = box[2] - box[0], box[3] - box[1]
    physical_width = float(source_width_px) * float(microns_per_pixel)
    bar_w = int(round(pane_w * MICRONS / physical_width))
    if not (0 < bar_w < 0.90 * pane_w):
        raise ValueError(
            f"{LABEL} scale bar is {bar_w} px in a {pane_w} px pane; "
            f"source width is {physical_width:g} microns."
        )

    bar_h = max(8, int(round(0.032 * pane_h)))
    x0 = int(round(box[0] + 0.5 * (pane_w - bar_w)))
    y0 = int(round(box[3] - 0.155 * pane_h))
    x1 = x0 + bar_w
    y1 = y0 + bar_h

    font = _font(max(28, int(round(0.052 * pane_h))))
    draw = ImageDraw.Draw(canvas)
    text_box = draw.textbbox((0, 0), LABEL, font=font, stroke_width=3)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    text_x = int(round(x0 + 0.5 * (bar_w - text_w)))
    text_y = int(round(y0 - text_h - 0.018 * pane_h))

    draw.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), fill="white")
    draw.rectangle((x0, y0, x1, y1), fill="black")
    draw.text(
        (text_x, text_y),
        LABEL,
        fill="black",
        font=font,
        stroke_width=3,
        stroke_fill="white",
    )


def patch_png(
    path: Path,
    *,
    box: tuple[int, int, int, int],
    source_width_px: int,
    microns_per_pixel: float,
) -> None:
    canvas = Image.open(path).convert("RGBA")
    draw_scale_bar(
        canvas,
        box,
        source_width_px=source_width_px,
        microns_per_pixel=microns_per_pixel,
    )
    canvas.save(path)
    print(f"patched {path}")


def main() -> None:
    # Extended Data Fig. 4: HR target, IPF-Z tile in the bottom row.
    fig4_box = (1830, 1833, 2671, 2674)
    patch_png(
        ROOT / "Paper/Overleaf_version/figs/main_4x4_val_x230_lr_sr_hr_ipf.png",
        box=fig4_box,
        source_width_px=256,
        microns_per_pixel=1.0,
    )
    patch_png(
        ROOT / "Paper/Latest_EBSD_SR_Nature_NMI/figs/main_4x4_val_x230_lr_sr_hr_ipf.png",
        box=fig4_box,
        source_width_px=256,
        microns_per_pixel=1.0,
    )
    patch_png(
        ROOT / "Paper/Overleaf_version/figs/main_4x4_Ti-6Al-4V_lr_sr_hr_ipf.png",
        box=fig4_box,
        source_width_px=128,
        microns_per_pixel=0.6,
    )
    patch_png(
        ROOT / "Paper/Latest_EBSD_SR_Nature_NMI/figs/main_4x4_Ti64DIC_lr_sr_hr_ipf.png",
        box=fig4_box,
        source_width_px=128,
        microns_per_pixel=0.6,
    )

    # Extended Data Fig. 5: HR target, IPF-Z tile in panel b.
    stagewise_box = (6601, 4614, 7438, 5451)
    patch_png(
        ROOT / "Paper/Overleaf_version/figs/main_stagewise_progression.png",
        box=stagewise_box,
        source_width_px=256,
        microns_per_pixel=1.0,
    )
    patch_png(
        ROOT / "Paper/Latest_EBSD_SR_Nature_NMI/figs/main_stagewise_progression.png",
        box=stagewise_box,
        source_width_px=256,
        microns_per_pixel=1.0,
    )


if __name__ == "__main__":
    main()
