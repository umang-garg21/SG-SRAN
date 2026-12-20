"""Shared physical scale-bar styling for manuscript figures."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


Position = Literal["lower right", "upper right", "lower center", "upper center"]
DEFAULT_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def draw_boxed_scale_bar(
    ax: plt.Axes,
    image_shape: tuple[int, ...],
    *,
    microns: float,
    microns_per_pixel: float,
    label: str,
    position: Position = "lower right",
    fontsize: float = 7.6,
    margin_x_fraction: float = 0.0,
    margin_y_fraction: float = 0.0,
    min_box_width_fraction: float = 0.24,
    min_box_height_fraction: float = 0.155,
) -> None:
    """Draw a black physical scale and label on an opaque white corner box."""
    height, width = image_shape[:2]
    bar_px = float(microns) / float(microns_per_pixel)
    if not (0.0 < bar_px < 0.90 * width):
        raise ValueError(
            f"Scale bar {microns:g} microns is {bar_px:.1f} px, "
            f"which does not fit within image width {width}."
        )

    pad_x = max(2.0, 0.025 * width)
    box_w = max(bar_px + 2.0 * pad_x, min_box_width_fraction * width)
    box_h = max(12.0, min_box_height_fraction * height)
    margin_x = margin_x_fraction * width
    margin_y = margin_y_fraction * height
    if position.endswith("right"):
        x_box = width - margin_x - box_w
    else:
        x_box = 0.5 * (width - box_w)
    y_box = margin_y if position.startswith("upper") else height - margin_y - box_h

    ax.add_patch(
        plt.Rectangle(
            (x_box, y_box),
            box_w,
            box_h,
            facecolor="white",
            edgecolor="none",
            zorder=8,
        )
    )
    ax.text(
        x_box + 0.5 * box_w,
        y_box + 0.34 * box_h,
        label,
        ha="center",
        va="center",
        color="black",
        fontsize=fontsize,
        fontweight="bold",
        zorder=9,
    )

    bar_h = max(2.0, 0.025 * height)
    x_bar = x_box + 0.5 * (box_w - bar_px)
    y_bar = y_box + 0.70 * box_h
    ax.add_patch(
        plt.Rectangle(
            (x_bar, y_bar),
            bar_px,
            bar_h,
            facecolor="black",
            edgecolor="black",
            linewidth=0.4,
            zorder=9,
        )
    )


def _font(size: int) -> ImageFont.ImageFont:
    if DEFAULT_FONT.exists():
        return ImageFont.truetype(str(DEFAULT_FONT), size=size)
    return ImageFont.load_default()


def draw_boxed_scale_bar_pil(
    canvas: Image.Image,
    pane_box: tuple[int, int, int, int],
    *,
    source_width_px: int,
    microns_per_pixel: float,
    microns: float = 50.0,
    label: str = "50 \u00b5m",
    position: Position = "lower right",
    margin_x_fraction: float = 0.0,
    margin_y_fraction: float = 0.0,
    min_box_width_fraction: float = 0.24,
    min_box_height_fraction: float = 0.155,
) -> tuple[int, int, int, int]:
    """PIL counterpart of :func:`draw_boxed_scale_bar` for composite PNGs."""
    x_pane, y_pane, x_pane_1, y_pane_1 = pane_box
    pane_w = x_pane_1 - x_pane
    pane_h = y_pane_1 - y_pane
    physical_width = float(source_width_px) * float(microns_per_pixel)
    bar_w = int(round(pane_w * float(microns) / physical_width))
    if not (0 < bar_w < 0.90 * pane_w):
        raise ValueError(
            f"Scale bar {microns:g} microns is {bar_w} px in a {pane_w} px pane; "
            f"source width is {physical_width:g} microns."
        )

    pad_x = max(4, int(round(0.018 * pane_w)))
    pad_y = max(4, int(round(0.018 * pane_h)))
    font = _font(max(12, int(round(0.075 * min(pane_w, pane_h)))))
    text_box = ImageDraw.Draw(canvas).textbbox((0, 0), label, font=font)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    bar_h = max(3, int(round(0.025 * pane_h)))
    content_gap = max(3, int(round(0.018 * pane_h)))
    box_w = max(
        bar_w + 2 * pad_x,
        text_w + 2 * pad_x,
        int(round(min_box_width_fraction * pane_w)),
    )
    box_h = max(
        pad_y + text_h + content_gap + bar_h + pad_y,
        int(round(min_box_height_fraction * pane_h)),
    )
    margin_x = int(round(margin_x_fraction * pane_w))
    margin_y = int(round(margin_y_fraction * pane_h))
    if position.endswith("right"):
        x0 = x_pane_1 - margin_x - box_w
    else:
        x0 = x_pane + int(round(0.5 * (pane_w - box_w)))
    y0 = (
        y_pane + margin_y
        if position.startswith("upper")
        else y_pane_1 - margin_y - box_h
    )
    x1 = x0 + box_w
    y1 = y0 + box_h

    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x0, y0, x1, y1), fill="white")

    text_x = int(round(x0 + 0.5 * (box_w - text_w)))
    text_y = y0 + pad_y - text_box[1]
    draw.text((text_x, text_y), label, fill="black", font=font)

    x_bar = int(round(x0 + 0.5 * (box_w - bar_w)))
    y_bar = y0 + pad_y + text_h + content_gap
    draw.rectangle((x_bar, y_bar, x_bar + bar_w, y_bar + bar_h), fill="black")
    return x0, y0, x1, y1
