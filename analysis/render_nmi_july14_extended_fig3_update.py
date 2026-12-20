#!/usr/bin/env python3
"""Render corrected Extended Data Fig. 3 assets for the July14 NMI copy."""

from __future__ import annotations

import json
from pathlib import Path

from render_aaai_extended_visual_updates import (
    IN718_DIRS,
    IN718_ROOT,
    LEARNED_COLUMNS,
    OPEN718_IPFZ_DIR,
    OPEN718_SOURCE,
    ROOT,
    TI64_DIRS,
    TI64_ROOT,
    RawDataset,
    _open718_full_panels,
    _raw_panels,
    _render_model_grid,
    _set_style,
)

PAPER_DIR = ROOT / "Paper/EBSD_paper_July14/Latest_EBSD_SR_Nature_NMI"
FIG_DIR = PAPER_DIR / "figs"
EVAL_DIR = PAPER_DIR / "evals"


def render_extended_fig3() -> dict[str, object]:
    in718 = RawDataset(
        name="IN718",
        symmetry="Oh",
        dirs=IN718_DIRS,
        samples=(0, 1, 2),
        label_prefix="Test",
    )
    in718_rows = [("Open718", _open718_full_panels())]
    in718_rows.extend((f"Test {sample_id}", _raw_panels(in718, sample_id)) for sample_id in in718.samples)
    in718_out = FIG_DIR / "in718_direct_reynolds_model_comparison_ipfz.png"
    in718_meta = _render_model_grid(
        rows=in718_rows,
        symmetry="Oh",
        out_png=in718_out,
        title=None,
        key_title="FCC\nIPF-Z key",
        ocrp_label="SG-SRAN",
    )

    ti64 = RawDataset(
        name="Ti64 DIC",
        symmetry="D6h",
        dirs=TI64_DIRS,
        samples=(0, 1, 2, 3),
        label_prefix="Test",
    )
    ti64_rows = [(f"Test {sample_id}", _raw_panels(ti64, sample_id)) for sample_id in ti64.samples]
    ti64_out = FIG_DIR / "ti64_dic_model_comparison_ipfz.png"
    ti64_meta = _render_model_grid(
        rows=ti64_rows,
        symmetry="D6h",
        out_png=ti64_out,
        title=None,
        key_title="HCP\nIPF-Z key",
        ocrp_label="SG-SRAN",
    )
    return {
        "in718": {
            **in718_meta,
            "in718_root": str(IN718_ROOT),
            "open718_source": str(PAPER_DIR / OPEN718_SOURCE.name),
            "open718_source_matches_shared_copy": (PAPER_DIR / OPEN718_SOURCE.name).exists(),
            "open718_full_map_cache": str(OPEN718_IPFZ_DIR),
            "samples_after_open718": list(in718.samples),
            "columns": [label for label, _ in LEARNED_COLUMNS],
        },
        "ti64_dic": {
            **ti64_meta,
            "ti64_root": str(TI64_ROOT),
            "samples": list(ti64.samples),
            "columns": [label for label, _ in LEARNED_COLUMNS],
        },
    }


def main() -> int:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "extended_fig3": render_extended_fig3(),
    }
    out_json = EVAL_DIR / "nmi_july14_extended_fig3_update_provenance.json"
    out_json.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
