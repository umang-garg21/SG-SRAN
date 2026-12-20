#!/usr/bin/env python3
"""Prepare a controlled IN718 SG-SRAN 5x5 support-window ablation."""

from __future__ import annotations

import json
import shlex
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/data/home/umang/miniconda3/envs/material/bin/python")
BASE_EXP = (
    ROOT
    / "experiments"
    / "IN718"
    / "direct_reynolds_isometric_seed_runs"
    / "ocrp_direct_reynolds_isometric_l4_s42"
)
NEW_EXP = (
    ROOT
    / "experiments"
    / "IN718"
    / "direct_reynolds_isometric_seed_runs"
    / "ocrp_direct_reynolds_isometric_l4_s42_w5window_20260717_2256"
)
OUT_DIR = ROOT / "analysis" / "out" / "in718_ocrp_w5window_ablation_20260717_2256"
CONFIG_NAME = "config_new.json"
GPU = 2


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def main() -> None:
    if (NEW_EXP / "checkpoints" / "best_model.pt").exists():
        raise FileExistsError(f"Refusing to overwrite completed run: {NEW_EXP}")

    cfg = read_json(BASE_EXP / CONFIG_NAME)
    cfg["checkpoints_dir"] = str(NEW_EXP / "checkpoints")
    cfg["seed"] = 42

    # Controlled ablation: change only the local support geometry to 5x5.
    cfg["window_size"] = 5
    cfg["cluster_window_size"] = 5

    cfg["save_last_checkpoint"] = True
    cfg["save_epoch_checkpoints"] = False
    cfg["final_viz"] = True
    cfg["plot_loss_curves"] = True
    cfg["viz_sample_index"] = 0
    cfg["viz_sample_key"] = None
    cfg.setdefault("logging", {})["save_best_only"] = True
    cfg["in718_w5_window_ablation"] = {
        "role": "controlled_support_window_ablation",
        "base_experiment": str(BASE_EXP),
        "changed_hyperparameters": {
            "window_size": 5,
            "cluster_window_size": 5,
        },
        "unchanged": [
            "dataset split",
            "seed",
            "learning rate",
            "L4 direct-Reynolds isometric embedding",
            "feature-distance cluster threshold",
            "LR and HR refinement kernels",
        ],
    }

    NEW_EXP.mkdir(parents=True, exist_ok=True)
    (NEW_EXP / "logs").mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(NEW_EXP / CONFIG_NAME, cfg)

    train_cmd = shell_join(
        [
            PYTHON,
            ROOT / "training" / "train_iso_embedding_ocrp.py",
            "--exp_dir",
            NEW_EXP,
            "--config",
            CONFIG_NAME,
            "--gpu_ids",
            str(GPU),
        ]
    )
    infer_cmd = shell_join(
        [
            PYTHON,
            ROOT / "inference" / "infer_iso_embedding_sr_attn.py",
            "--exp_dir",
            NEW_EXP,
            "--config",
            CONFIG_NAME,
            "--checkpoint",
            "best_model.pt",
            "--split",
            "Test",
            "--out_dir",
            NEW_EXP / "inference" / "test_best",
            "--skip_ipf",
        ]
    )
    eval_common = [
        PYTHON,
        ROOT / "analysis" / "evaluate_single_sgsran_summary.py",
        "--symmetry",
        "O",
        "--device",
        "cuda:0",
        "--composition-device",
        "cuda:0",
        "--chunk-centers",
        "8192",
    ]
    eval_new_cmd = shell_join(
        eval_common
        + [
            "--summary",
            NEW_EXP / "inference" / "test_best" / "summary.json",
            "--label",
            "SG-SRAN w5 window",
            "--task",
            "IN718 4x4 w5 support-window ablation",
            "--out-json",
            OUT_DIR / "metrics_w5window.json",
            "--out-csv",
            OUT_DIR / "metrics_w5window.csv",
        ]
    )
    eval_base_cmd = shell_join(
        eval_common
        + [
            "--summary",
            BASE_EXP / "inference" / "test_best" / "summary.json",
            "--label",
            "SG-SRAN current w9 window",
            "--task",
            "IN718 4x4 current support-window baseline",
            "--out-json",
            OUT_DIR / "metrics_current_w9.json",
            "--out-csv",
            OUT_DIR / "metrics_current_w9.csv",
        ]
    )

    launch = NEW_EXP / "logs" / "launch_train_infer_eval.sh"
    launch.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"cd {shlex.quote(str(ROOT))}\n"
        f"export CUDA_VISIBLE_DEVICES={GPU}\n"
        "echo \"[$(date)] starting IN718 SG-SRAN 5x5 support-window ablation\"\n"
        f"{train_cmd} > {shlex.quote(str(NEW_EXP / 'logs' / 'tmux_train.log'))} 2>&1\n"
        f"touch {shlex.quote(str(NEW_EXP / 'logs' / 'train.done'))}\n"
        "echo \"[$(date)] training done; running Test inference\"\n"
        f"{infer_cmd} > {shlex.quote(str(NEW_EXP / 'logs' / 'tmux_infer_test_best.log'))} 2>&1\n"
        f"touch {shlex.quote(str(NEW_EXP / 'logs' / 'infer_test_best.done'))}\n"
        "echo \"[$(date)] inference done; evaluating ablation and current baseline\"\n"
        f"{eval_new_cmd} > {shlex.quote(str(OUT_DIR / 'metrics_w5window.log'))} 2>&1\n"
        f"{eval_base_cmd} > {shlex.quote(str(OUT_DIR / 'metrics_current_w9.log'))} 2>&1\n"
        f"touch {shlex.quote(str(OUT_DIR / 'metrics.done'))}\n"
        "echo \"[$(date)] complete\"\n",
        encoding="utf-8",
    )
    launch.chmod(launch.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    notes = NEW_EXP / "RUN_NOTES.md"
    notes.write_text(
        "# IN718 SG-SRAN 5x5 support-window ablation\n\n"
        "Controlled test requested to see whether the Ti64-style smaller local support window improves IN718.\n\n"
        "Changed from the current IN718 seed-42 Reynolds/L4 model:\n"
        "- `window_size`: 9 -> 5\n"
        "- `cluster_window_size`: unset -> 5\n\n"
        "Kept fixed: seed 42, dataset split, learning rate, feature-distance threshold, LR/HR refinement kernels, "
        "and direct-Reynolds isometric L4 representation.\n\n"
        f"Launch script: `{launch}`\n"
        f"Metric outputs: `{OUT_DIR}`\n",
        encoding="utf-8",
    )

    manifest = {
        "experiment": "IN718 SG-SRAN 5x5 support-window ablation",
        "base_experiment": str(BASE_EXP),
        "new_experiment": str(NEW_EXP),
        "config": str(NEW_EXP / CONFIG_NAME),
        "launch": str(launch),
        "gpu": GPU,
        "outputs": {
            "new_metrics_json": str(OUT_DIR / "metrics_w5window.json"),
            "current_metrics_json": str(OUT_DIR / "metrics_current_w9.json"),
            "metrics_done": str(OUT_DIR / "metrics.done"),
        },
    }
    write_json(OUT_DIR / "manifest.json", manifest)

    print(f"Wrote {NEW_EXP / CONFIG_NAME}")
    print(f"Wrote {launch}")
    print(f"Wrote {notes}")
    print(f"Wrote {OUT_DIR / 'manifest.json'}")
    print("tmux session: in718_ocrp_w5window")


if __name__ == "__main__":
    main()
