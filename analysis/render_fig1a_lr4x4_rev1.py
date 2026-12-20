#!/usr/bin/env python3
"""Revise Fig. 1a (reviewer R1-10): show the actual 4x4 LR input.

The submitted Fig. 1a LR panel displayed every fourth *row* of the Open718 map over a
darkened copy of the HR map, which reads as reduced contrast rather than reduced
spatial sampling. This script renders the HR map subsampled at every fourth point
along *both* axes (the benchmark's 4x4 input), displays each LR sample as a 4x4 HR
block (nearest-neighbour expansion, for display only), and pastes it over the LR
panel of the composite. The original composite is left untouched; output is written
to a new file.
"""

from __future__ import annotations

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

from utils.quat_ops import format_quaternions, to_scalar_first  # noqa: E402
from utils.symmetry_utils import resolve_symmetry  # noqa: E402
from visualization.ipf_render import render_ipf_rgb  # noqa: E402

SOURCE = ROOT / "Paper/Submit_version_all/Open_718_Test_hr_x_block_0.npy"
COMPOSITE = ROOT / "Manuscript_check/Submit_version_clean/figs/SR_issue_illustrated.png"
OUTPUT = ROOT / "Manuscript_check/Submit_version_revision1_marked/figs/SR_issue_illustrated_rev1.png"
LR_BOX = (185, 155, 1042, 815)      # x0, y0, x1, y1 of the LR map pane in the composite
KEY_BOX = (812, 140, 1042, 372)      # IPF key inset kept from the original pane
STRIDE = 4


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.max() <= 1.0 + 1e-6:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).round().astype(np.uint8)


def main() -> None:
    q = np.asarray(np.load(SOURCE), dtype=np.float32)
    sym = resolve_symmetry("Oh")
    q = format_quaternions(to_scalar_first(q), normalize=True, hemisphere=True,
                           reduce_fz=True, sym=sym, to_quat_first=False)
    h, w = q.shape[:2]
    lr = q[::STRIDE, ::STRIDE]
    lr_rgb = to_uint8(render_ipf_rgb(lr, sym, ref_dir="Z"))
    blocks = np.repeat(np.repeat(lr_rgb, STRIDE, axis=0), STRIDE, axis=1)[:h, :w]

    comp = Image.open(COMPOSITE).convert("RGBA")
    key = comp.crop(KEY_BOX)
    x0, y0, x1, y1 = LR_BOX
    pane = Image.fromarray(blocks, "RGB").resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)
    comp.paste(pane.convert("RGBA"), (x0, y0))
    comp.paste(key, (KEY_BOX[0], KEY_BOX[1]), key)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    comp.save(OUTPUT)
    print(f"HR {h}x{w}; LR {lr.shape[0]}x{lr.shape[1]} -> {OUTPUT}")


if __name__ == "__main__":
    main()
