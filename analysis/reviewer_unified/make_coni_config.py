#!/usr/bin/env python3
"""Create the IN718->CoNi zero-shot experiment dir for the unified C1 model.

  python analysis/reviewer_unified/make_coni_config.py config      # CPU, idempotent
  python analysis/reviewer_unified/make_coni_config.py checkpoint  # copy C1 s42 best_model.pt (needs finished training)

New dir: experiments/Zero_shot_performance_CoNi_x250/unified_C1_s42
         -> /data3/umang/Reynolds-QSR_reviewer_runs/Zero_shot_performance_CoNi_x250/unified_C1_s42
Config = old CoNi config (ocrp_direct_reynolds_isometric_l4_s42) with every model /
architecture / decoder field taken from the C1 s42 config. Dataset and run/IO fields
(dataset_root, batch_size, train_take_first, viz/logging) stay CoNi. checkpoints_dir
points inside the new dir, which holds a byte-identical copy of C1 s42 best_model.pt
(sha256 recorded and checked), so inference can never write into another run.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_common as rc  # noqa: E402

# Kept from the CoNi config (dataset / loader / logging); everything else comes from C1.
CONI_KEYS = {
    "dataset_root", "batch_size", "train_take_first", "num_workers", "persistent_workers",
    "prefetch_factor", "pin_memory", "preload", "preload_torch", "memory_debug_every",
    "cuda_empty_cache_every", "min_free_cuda_gb", "save_every", "viz_every", "viz_ref_dir",
    "viz_sample_key", "viz_sample_index", "final_viz", "plot_loss_curves", "save_last_checkpoint",
    "save_epoch_checkpoints", "print_model_summary", "logging", "smoke_test",
}
C1_PROVENANCE = {"in718_w5_window_ablation", "reviewer_cluster_threshold", "reviewer_ti64_conv"}
OLD_RUN_NAMES = ("ocrp_direct_reynolds_isometric_l4_s42", "sgsran_w5_cluster5deg_ti64conv_s42")


def build() -> dict:
    old = json.loads((rc.CONI_OLD / "config_new.json").read_text())
    c1 = json.loads((rc.c1_run(42) / "config_new.json").read_text())
    new: dict = {}
    for k, v in c1.items():
        if k in C1_PROVENANCE or k == "checkpoints_dir":
            continue
        new[k] = old[k] if k in CONI_KEYS and k in old else v
    for k in CONI_KEYS:
        if k in old and k not in new:
            new[k] = old[k]
    new["checkpoints_dir"] = str(rc.CONI_NEW / "checkpoints")
    new["reviewer_unified_coni"] = {
        "purpose": "IN718->CoNi zero-shot with the unified C1 IN718 SG-SRAN (seed 42)",
        "source_coni_config": str(rc.CONI_OLD.relative_to(rc.ROOT) / "config_new.json"),
        "model_fields_from": str(rc.c1_run(42).relative_to(rc.ROOT) / "config_new.json"),
        "kept_from_coni": sorted(k for k in CONI_KEYS if k in old),
        "checkpoint": "checkpoints/best_model.pt = byte copy of C1 s42 best_model.pt (sha256 in checkpoint_source.json)",
    }
    text = json.dumps(new, indent=2)
    for name in OLD_RUN_NAMES:  # no path of the source runs may survive
        bad = [k for k, v in rc.flatten_items(new) if isinstance(v, str) and name in v and k != "reviewer_unified_coni.model_fields_from"
               and k != "reviewer_unified_coni.source_coni_config"]
        assert not bad, (name, bad)
    assert new["checkpoints_dir"].startswith(str(rc.CONI_NEW)), new["checkpoints_dir"]
    assert new["dataset_root"].endswith("Scan1_x250_QSR_x4"), new["dataset_root"]
    assert new["window_size"] == 5 and new["cluster_threshold_deg"] == 5.0 and new["use_hr_conv2"] is False
    return json.loads(text)


def make_dir() -> None:
    rc.CONI_NEW_REAL.mkdir(parents=True, exist_ok=True)
    (rc.CONI_NEW_REAL / "logs").mkdir(exist_ok=True)
    (rc.CONI_NEW_REAL / "checkpoints").mkdir(exist_ok=True)
    if not rc.CONI_NEW.exists():
        rc.CONI_NEW.symlink_to(rc.CONI_NEW_REAL)
    assert rc.CONI_NEW.resolve() == rc.CONI_NEW_REAL.resolve(), rc.CONI_NEW.resolve()


def cmd_config() -> None:
    make_dir()
    cfg = build()
    path = rc.CONI_NEW / "config_new.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise SystemExit(f"{path} exists and differs from the generated config; refusing to overwrite")
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {path}")


def cmd_checkpoint() -> None:
    src = rc.c1_run(42) / "checkpoints/best_model.pt"
    rc.require(src, rc.CONI_NEW / "config_new.json", finished_runs=(rc.c1_run(42),))
    dst = rc.CONI_NEW / "checkpoints/best_model.pt"
    sh = rc.sha256(src)
    if dst.exists():
        if rc.sha256(dst) != sh:
            raise SystemExit(f"{dst} exists but differs from {src}; refusing to overwrite (delete it by hand if intended)")
    else:
        shutil.copy2(src, dst)
    assert rc.sha256(dst) == sh
    rc.write_json(rc.CONI_NEW / "checkpoint_source.json", {"source": str(src), "sha256": sh, "copy": str(dst)})


if __name__ == "__main__":
    {"config": cmd_config, "checkpoint": cmd_checkpoint}[sys.argv[1]]()
