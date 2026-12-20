#!/usr/bin/env python3
"""Flattened config diffs used in the README.

  python analysis/reviewer_unified/config_diff.py c1_vs_ti64   # C1 s42 vs Ti-6Al-4V s42
  python analysis/reviewer_unified/config_diff.py coni         # old CoNi vs new CoNi (unified_C1_s42)
  python analysis/reviewer_unified/config_diff.py A.json B.json

Paths, provenance blocks and logging/visualisation keys are listed separately as
"ignored". A key is marked [not read] if its name does not occur in the trainer,
the inference loader or the config utilities (so it cannot change the model).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

PROVENANCE_PREFIXES = ("in718_w5_window_ablation", "reviewer_", "ocrp_rerun_note", "seed_sweep",
                       "fresh_ti64_dic_mclean_4x4", "unified_", "reviewer_unified")
PATH_KEYS = ("dataset_root", "checkpoints_dir", "decoder_table_cache_dir")
LOGGING_KEYS = ("viz_", "final_viz", "plot_loss_curves", "save_", "print_model_summary", "logging.",
                "num_workers", "persistent_workers", "prefetch_factor", "pin_memory", "preload",
                "memory_debug_every", "cuda_empty_cache_every", "min_free_cuda_gb", "smoke_test")
CONSUMER_SOURCES = [rc.ROOT / "training/train_iso_embedding_sr_attn.py", rc.ROOT / "training/config_utils.py",
                    rc.ROOT / "inference/infer_iso_embedding_sr_attn.py", rc.ROOT / "training/data_loading.py"]
_SRC = "\n".join(p.read_text() for p in CONSUMER_SOURCES if p.exists())


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def category(key: str) -> str:
    if key.startswith(PROVENANCE_PREFIXES):
        return "provenance"
    if key in PATH_KEYS:
        return "path"
    if key.startswith(LOGGING_KEYS):
        return "logging/io"
    return "model/training"


def read_by_code(key: str) -> bool:
    leaf = key.split(".")[-1]
    return re.search(rf"['\"]{re.escape(leaf)}['\"]|\.{re.escape(leaf)}\b", _SRC) is not None


def diff(a: dict, b: dict, name_a: str, name_b: str) -> str:
    fa, fb = flatten(a), flatten(b)
    rows = {"model/training": [], "path": [], "logging/io": [], "provenance": []}
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, "<absent>"), fb.get(k, "<absent>")
        if va != vb:
            rows[category(k)].append((k, va, vb))
    lines = [f"| key | {name_a} | {name_b} | read by code |", "|---|---|---|---|"]
    for k, va, vb in rows["model/training"]:
        lines.append(f"| `{k}` | {va} | {vb} | {'yes' if read_by_code(k) else 'NO (no effect)'} |")
    ign = [k for c in ("path", "logging/io", "provenance") for k, _, _ in rows[c]]
    lines.append("")
    lines.append(f"Ignored (paths / logging-io / provenance blocks), {len(ign)} keys: "
                 + ", ".join(f"`{k}`" for k in ign))
    return "\n".join(lines)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "c1_vs_ti64"
    if mode == "c1_vs_ti64":
        a = json.loads((rc.c1_run(42) / "config_new.json").read_text())
        b = json.loads((rc.TI64_S42 / "config_new.json").read_text())
        print(diff(a, b, "IN718 C1 s42", "Ti-6Al-4V s42"))
    elif mode == "coni":
        a = json.loads((rc.CONI_OLD / "config_new.json").read_text())
        b = json.loads((rc.CONI_NEW / "config_new.json").read_text())
        print(diff(a, b, "CoNi old (published s42)", "CoNi new (C1 s42)"))
    else:
        a, b = json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text())
        print(diff(a, b, Path(sys.argv[1]).parent.name, Path(sys.argv[2]).parent.name))


if __name__ == "__main__":
    main()
