#!/usr/bin/env python3
"""Prepare and launch five-seed Ti64 DIC McLean baseline runs.

The OCRP-w5-local primary-method five-seed sweep is prepared separately in
``experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs``.
This script creates fresh seed-specific folders for the learned comparators
used in the paper table so the Ti64_DIC main HCP benchmark can be reported as
five-seed means throughout.
"""

from __future__ import annotations

import argparse
import json
import shlex
import stat
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/data/home/umang/miniconda3/envs/material/bin/python")
DATASET_ROOT = Path("/data/home/umang/Materials/Materials_data_mount/datasets/Ti64_DIC_Mclean_QSR_x4")
BASE_ROOT = ROOT / "experiments" / "Ti64_DIC_Mclean_fresh_4x4_full_Train"
SWEEP_ROOT = BASE_ROOT / "baseline_seed_runs"
LAUNCH_ROOT = SWEEP_ROOT / "_launch"
SEEDS = [42, 43, 44, 45, 46]
GPUS = [0, 1, 2, 3, 4, 5, 6]

# Current OCRP-w5-local sessions occupy GPUs 0-4. Baseline workers on those
# GPUs wait for the matching session to exit before starting.
WAIT_FOR_TMUX_BY_GPU = {
    0: "ti64_w5_s42",
    1: "ti64_w5_s43",
    2: "ti64_w5_s44",
    3: "ti64_w5_s45",
    4: "ti64_w5_s46",
}


METHODS: list[dict[str, Any]] = [
    {
        "name": "EDSR",
        "slug": "edsr",
        "template_dir": "edsr_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 150,
    },
    {
        "name": "QEDSR",
        "slug": "qedsr",
        "template_dir": "qedsr_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 150,
    },
    {
        "name": "Atindama",
        "slug": "atindama",
        "template_dir": "atindama_inpainting_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "atindama",
        "weight": 150,
    },
    {
        "name": "Q-RBSA",
        "slug": "qrbsa",
        "template_dir": "qrbsa_adapted_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 300,
    },
    {
        "name": "RCAN",
        "slug": "rcan",
        "template_dir": "rcan_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 300,
    },
    {
        "name": "SAN",
        "slug": "san",
        "template_dir": "san_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 300,
    },
    {
        "name": "HAN",
        "slug": "han",
        "template_dir": "han_4x4_fresh_ti64_dic_mclean",
        "config": "config.json",
        "kind": "jangid",
        "weight": 300,
    },
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")


def make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(p)) for p in parts)


def split_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("Train", "Val", "Test"):
        files = sorted((DATASET_ROOT / split / "HR_Data").glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No HR npy files for {split}: {DATASET_ROOT / split / 'HR_Data'}")
        counts[split] = len(files)
    return counts


def strip_run_specific(cfg: dict[str, Any]) -> None:
    for key in (
        "fewshot",
        "fewshot_mode",
        "fewshot_take_first",
        "take_first",
        "train_take_first",
        "val_take_first",
        "test_take_first",
        "zeroshot",
        "zeroshot_mode",
        "source_dataset_root",
        "target_dataset_root",
        "checkpoints_dir",
    ):
        cfg.pop(key, None)


def patch_config(template: dict[str, Any], method: dict[str, Any], seed: int, exp_dir: Path) -> dict[str, Any]:
    cfg = deepcopy(template)
    strip_run_specific(cfg)
    cfg["dataset_root"] = str(DATASET_ROOT)
    cfg["symmetry_group"] = "D6h"
    cfg["symmetry"] = "D6h"
    cfg["crystal"] = "hcp"
    cfg["scale"] = [4, 4]
    cfg["upsample_factor"] = [4, 4]
    cfg["seed"] = int(seed)
    cfg["save_every"] = 0
    cfg["viz_every"] = 0
    cfg["save_last_checkpoint"] = False
    cfg["save_epoch_checkpoints"] = False
    cfg["final_viz"] = False
    cfg["plot_loss_curves"] = True
    cfg.setdefault("logging", {})
    cfg["logging"]["save_best_only"] = True
    cfg["logging"]["tensorboard"] = False
    cfg["logging"]["val_freq"] = 1
    cfg["ti64_dic_mclean_5seed"] = {
        "dataset_root": str(DATASET_ROOT),
        "split_policy": "Use existing Train/Val/Test split present in the dataset.",
        "split_counts": split_counts(),
        "template_config": str(BASE_ROOT / method["template_dir"] / method["config"]),
        "seed": int(seed),
        "fresh_seed_exp_dir": str(exp_dir),
    }
    return cfg


def train_command(run: dict[str, Any]) -> str:
    exp_dir = Path(run["exp_dir"])
    cfg = run["config_name"]
    gpu = str(run["gpu"])
    if run["kind"] == "atindama":
        parts = [
            PYTHON,
            ROOT / "training" / "train_atindama_inpainting.py",
            "--exp_dir",
            exp_dir,
            "--config",
            cfg,
            "--gpu",
            gpu,
        ]
    else:
        parts = [
            PYTHON,
            ROOT / "training" / "train_jangid_baseline.py",
            "--exp_dir",
            exp_dir,
            "--config",
            cfg,
            "--skip_viz",
            "--gpu",
            gpu,
        ]
    return shell_join(parts)


def infer_command(run: dict[str, Any]) -> str:
    exp_dir = Path(run["exp_dir"])
    cfg = run["config_name"]
    out_dir = exp_dir / "inference" / "test_best"
    gpu = str(run["gpu"])
    if run["kind"] == "atindama":
        parts = [
            PYTHON,
            ROOT / "inference" / "infer_atindama_inpainting.py",
            "--exp_dir",
            exp_dir,
            "--config",
            cfg,
            "--checkpoint",
            "best_model.pt",
            "--split",
            "Test",
            "--out_dir",
            out_dir,
            "--max_visualizations",
            "0",
            "--gpu",
            gpu,
        ]
    else:
        parts = [
            PYTHON,
            ROOT / "inference" / "infer_jangid_baseline.py",
            "--exp_dir",
            exp_dir,
            "--config",
            cfg,
            "--checkpoint",
            "best_model.pt",
            "--split",
            "Test",
            "--out_dir",
            out_dir,
            "--max_visualizations",
            "0",
            "--gpu",
            gpu,
        ]
    return shell_join(parts)


def env_prefix(gpu: int) -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={gpu} "
        "MPLCONFIGDIR=/tmp/matplotlib "
        "NUMBA_CACHE_DIR=/tmp/numba"
    )


def build_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    gpu_load = {gpu: 0 for gpu in GPUS}
    for method in METHODS:
        template_path = BASE_ROOT / method["template_dir"] / method["config"]
        if not template_path.exists():
            raise FileNotFoundError(template_path)
        template = read_json(template_path)
        for seed in SEEDS:
            gpu = min(GPUS, key=lambda g: gpu_load[g])
            gpu_load[gpu] += int(method["weight"])
            exp_dir = SWEEP_ROOT / f"{method['slug']}_s{seed}"
            config_path = exp_dir / method["config"]
            cfg = patch_config(template, method, seed, exp_dir)
            write_json(config_path, cfg)
            (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
            runs.append(
                {
                    "method": method["name"],
                    "slug": method["slug"],
                    "seed": int(seed),
                    "kind": method["kind"],
                    "gpu": int(gpu),
                    "exp_dir": str(exp_dir),
                    "config_name": method["config"],
                    "config_path": str(config_path),
                    "checkpoint": str(exp_dir / "checkpoints" / "best_model.pt"),
                    "inference_dir": str(exp_dir / "inference" / "test_best"),
                    "summary": str(exp_dir / "inference" / "test_best" / "summary.json"),
                    "train_log": str(exp_dir / "logs" / "train.log"),
                    "infer_log": str(exp_dir / "logs" / "infer.log"),
                    "weight": int(method["weight"]),
                }
            )
    return runs


def write_worker(path: Path, gpu: int, runs: list[dict[str, Any]]) -> None:
    wait_session = WAIT_FOR_TMUX_BY_GPU.get(gpu)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(ROOT))}",
        f"mkdir -p {shlex.quote(str(path.parent / 'logs'))}",
        f"echo \"[$(date)] worker starting on GPU {gpu}: {path.name}\"",
    ]
    if wait_session:
        lines.extend(
            [
                f"while tmux has-session -t {shlex.quote(wait_session)} 2>/dev/null; do",
                f"  echo \"[$(date)] GPU {gpu} waiting for {wait_session}\"",
                "  sleep 120",
                "done",
            ]
        )

    for run in runs:
        exp_dir = Path(run["exp_dir"])
        logs = exp_dir / "logs"
        summary = exp_dir / "inference" / "test_best" / "summary.json"
        best_model = exp_dir / "checkpoints" / "best_model.pt"
        train_log = Path(run["train_log"])
        infer_log = Path(run["infer_log"])
        label = f"{run['method']} seed {run['seed']}"
        lines.extend(
            [
                f"echo \"[$(date)] === {label} ===\"",
                f"mkdir -p {shlex.quote(str(logs))}",
                f"if [[ -f {shlex.quote(str(summary))} ]]; then",
                f"  echo \"[$(date)] {label}: summary exists; skipping.\"",
                "else",
                f"  if [[ ! -f {shlex.quote(str(best_model))} ]]; then",
                f"    echo \"[$(date)] {label}: training on GPU {gpu}\"",
                f"    {env_prefix(gpu)} {train_command(run)} > {shlex.quote(str(train_log))} 2>&1",
                f"    touch {shlex.quote(str(logs / 'train.done'))}",
                "  else",
                f"    echo \"[$(date)] {label}: best checkpoint exists; skipping training.\"",
                "  fi",
                f"  echo \"[$(date)] {label}: inference on GPU {gpu}\"",
                f"  {env_prefix(gpu)} {infer_command(run)} > {shlex.quote(str(infer_log))} 2>&1",
                f"  touch {shlex.quote(str(logs / 'infer.done'))}",
                "fi",
                "",
            ]
        )
    lines.extend(
        [
            f"touch {shlex.quote(str(path.with_suffix('.done')))}",
            f"echo \"[$(date)] worker done: {path.name}\"",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    make_executable(path)


def write_launcher(manifest: dict[str, Any], session_prefix: str) -> Path:
    launcher = LAUNCH_ROOT / "launch_tmux.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for worker in manifest["workers"]:
        session = f"{session_prefix}_g{worker['gpu']}"
        lines.append(
            f"if ! tmux has-session -t {shlex.quote(session)} 2>/dev/null; then "
            f"tmux new-session -d -s {shlex.quote(session)} {shlex.quote(worker['script'])}; fi"
        )
    launcher.write_text("\n".join(lines) + "\n")
    make_executable(launcher)
    return launcher


def launch(manifest: dict[str, Any], session_prefix: str) -> None:
    for worker in manifest["workers"]:
        session = f"{session_prefix}_g{worker['gpu']}"
        if subprocess.run(["tmux", "has-session", "-t", session]).returncode == 0:
            print(f"tmux session already exists: {session}")
            continue
        subprocess.run(["tmux", "new-session", "-d", "-s", session, worker["script"]], check=True)
        print(f"launched {session}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--session-prefix", default="ti64_base5")
    args = parser.parse_args()

    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    LAUNCH_ROOT.mkdir(parents=True, exist_ok=True)
    runs = build_runs()

    by_gpu = {gpu: [] for gpu in GPUS}
    for run in runs:
        by_gpu[int(run["gpu"])].append(run)

    workers = []
    for gpu, gpu_runs in sorted(by_gpu.items()):
        script = LAUNCH_ROOT / f"worker_gpu{gpu}.sh"
        write_worker(script, gpu, gpu_runs)
        workers.append(
            {
                "gpu": gpu,
                "script": str(script),
                "n_runs": len(gpu_runs),
                "runs": [f"{r['method']} s{r['seed']}" for r in gpu_runs],
                "wait_for_tmux": WAIT_FOR_TMUX_BY_GPU.get(gpu),
            }
        )

    manifest = {
        "experiment": "Ti64_DIC_Mclean_fresh_4x4_full_Train_baselines_5seed",
        "root": str(ROOT),
        "dataset_root": str(DATASET_ROOT),
        "sweep_root": str(SWEEP_ROOT),
        "seeds": SEEDS,
        "gpus": GPUS,
        "methods": METHODS,
        "runs": runs,
        "workers": workers,
    }
    manifest_path = SWEEP_ROOT / "manifest.json"
    write_json(manifest_path, manifest)
    launcher = write_launcher(manifest, args.session_prefix)

    print(f"Prepared baseline five-seed sweep: {SWEEP_ROOT}")
    print(f"Manifest: {manifest_path}")
    print(f"Launcher: {launcher}")
    for worker in workers:
        wait = f" after {worker['wait_for_tmux']}" if worker["wait_for_tmux"] else ""
        print(f"GPU {worker['gpu']}{wait}: {', '.join(worker['runs'])}")

    if args.launch:
        launch(manifest, args.session_prefix)


if __name__ == "__main__":
    main()
