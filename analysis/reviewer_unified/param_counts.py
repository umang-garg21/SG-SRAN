#!/usr/bin/env python3
"""Trainable-parameter counts of the SG-SRAN variants, built from their configs (CPU).

Models are constructed with the inference loader's constructor-argument filter
(inference.infer_iso_embedding_sr_attn._init_param_names, MRO-aware) and loaded
strictly from best_model.pt, so the count is the count of the checkpoint that
produced the paper numbers. Baseline counts are the Table 1b values (not recomputed);
only the ratios to SG-SRAN are recomputed.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

import torch  # noqa: E402

from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint, _resolve_checkpoint  # noqa: E402
from training.config_utils import load_and_prepare_config  # noqa: E402

RUNS = [
    ("SG-SRAN IN718 published (9x9, 2 deg, IN718 conv) s42", rc.pub_run(42)),
    ("SG-SRAN IN718 C1 unified (5x5, 5 deg, Ti64 conv) s42", rc.c1_run(42)),
    ("SG-SRAN IN718 C2 (5x5, 5 deg, IN718 conv) s43", rc.C1_BASE / "sgsran_w5_cluster5deg_s43"),
    ("SG-SRAN Ti-6Al-4V (5x5, 5 deg) s42", rc.TI64_S42),
]
BASELINES_K = {"RCAN": 15594, "SAN": 15862, "HAN": 16073, "Q-RBSA": 6175,
               "Atindama": 25784, "EDSR": 7241, "QEDSR": 1815}


def count(exp: Path) -> tuple[int, int, str]:
    cfg = load_and_prepare_config(exp / "config_new.json")
    ckpt = _resolve_checkpoint(cfg, exp, "best_model.pt")
    model = _load_model_from_checkpoint(cfg, ckpt, device=torch.device("cpu"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total, str(ckpt)


def main() -> None:
    out = rc.step_dir("param_counts")
    rows = []
    for label, exp in RUNS:
        tr, tot, ck = count(exp)
        rows.append({"model": label, "trainable": tr, "total": tot, "checkpoint": ck})
        print(f"{label:58s} trainable={tr:,} total={tot:,}", flush=True)
    c1 = next(r["trainable"] for r in rows if "C1" in r["model"])
    pub = next(r["trainable"] for r in rows if "published" in r["model"])
    ti = next(r["trainable"] for r in rows if "Ti-6Al-4V" in r["model"])
    print("\nBaseline / SG-SRAN parameter ratios (baseline K from Table 1b):")
    print(f"{'baseline':10s} {'K':>7s} {'/C1 IN718':>10s} {'/published IN718':>17s} {'/Ti-6Al-4V':>11s}")
    for name, k in BASELINES_K.items():
        r = {"model": f"baseline {name} (Table 1b)", "trainable": k * 1000, "total": "",
             "ratio_vs_C1_IN718": k * 1000 / c1, "ratio_vs_published_IN718": k * 1000 / pub,
             "ratio_vs_Ti64": k * 1000 / ti, "checkpoint": "not recomputed"}
        rows.append(r)
        print(f"{name:10s} {k:7,d} {r['ratio_vs_C1_IN718']:10.0f} {r['ratio_vs_published_IN718']:17.0f} {r['ratio_vs_Ti64']:11.0f}")
    fields = ["model", "trainable", "total", "ratio_vs_C1_IN718", "ratio_vs_published_IN718", "ratio_vs_Ti64", "checkpoint"]
    with open(out / "param_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    rc.write_json(out / "param_counts.json", rows)


if __name__ == "__main__":
    main()
