#!/usr/bin/env python3
"""Prepare and optionally launch Ti64 DIC McLean 2x2/8x8 scaling runs.

This is the matched HCP scaling counterpart to the Ti64_DIC full-train 4x4
five-seed benchmark.  It builds x2/x8 dataset views from the existing Ti64 x4
HR tiles, then prepares seed-42 runs for OCRP-w5-local and the learned
baselines used in the paper.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import stat
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/data/home/umang/miniconda3/envs/material/bin/python")

SOURCE_DATASET = Path("/data/home/umang/Materials/Materials_data_mount/datasets/Ti64_DIC_Mclean_QSR_x4")
RUN_ROOT = ROOT / "experiments/direct_reynolds_isometric_scaling"
DATA_ROOT = RUN_ROOT / "datasets"
EXP_ROOT = RUN_ROOT / "Ti64_DIC_Mclean_full_Train"
LAUNCH_ROOT = RUN_ROOT / "_launch"

SOURCE_BASE = ROOT / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train"
BASELINE_SOURCE = SOURCE_BASE / "baseline_seed_runs"
OCRP_SOURCE = (
    SOURCE_BASE
    / "ocrp_w5local_seed_runs"
    / "ocrp_direct_reynolds_isometric_l6_w5local_s42"
)

SCALES = (2, 8)
SEED = 42
GPUS = (0, 1, 2, 3, 4, 5)

METHODS: list[dict[str, Any]] = [
    {"name": "Atindama inpainting", "slug": "atindama", "kind": "atindama", "source": "atindama_s42", "weight": 150},
    {"name": "EDSR", "slug": "edsr", "kind": "jangid", "source": "edsr_s42", "weight": 150},
    {"name": "QEDSR", "slug": "qedsr", "kind": "jangid", "source": "qedsr_s42", "weight": 150},
    {"name": "Q-RBSA-adapted", "slug": "qrbsa", "kind": "jangid", "source": "qrbsa_s42", "weight": 300},
    {"name": "RCAN", "slug": "rcan", "kind": "jangid", "source": "rcan_s42", "weight": 300},
    {"name": "SAN", "slug": "san", "kind": "jangid", "source": "san_s42", "weight": 300},
    {"name": "HAN", "slug": "han", "kind": "jangid", "source": "han_s42", "weight": 300},
    {"name": "OCRP w5-local", "slug": "ocrp_w5local", "kind": "ocrp", "source": OCRP_SOURCE, "weight": 220},
]

NAME_RE = re.compile(
    r"^(?P<ds>.+)_x4_(?P<split>train|val|test)_hr_(?P<axis>[xyz])_block_(?P<id>\d+)\.npy$",
    re.IGNORECASE,
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    return value


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.symlink_to(src)


def dataset_name(scale: int) -> str:
    return f"Ti64_DIC_Mclean_QSR_x{scale}"


def build_scale_dataset(scale: int) -> Path:
    if not (SOURCE_DATASET / "dataset_info.json").exists():
        raise FileNotFoundError(SOURCE_DATASET / "dataset_info.json")

    out_root = DATA_ROOT / dataset_name(scale)
    counts: dict[str, dict[str, int]] = {}
    splits: dict[str, dict[str, str]] = {}

    for split in ("Train", "Val", "Test"):
        split_lower = split.lower()
        hr_out = out_root / split / "HR_Data"
        lr_out = out_root / split / "LR_Data"
        hr_out.mkdir(parents=True, exist_ok=True)
        lr_out.mkdir(parents=True, exist_ok=True)

        source_hr_files = sorted((SOURCE_DATASET / split / "HR_Data").glob("*.npy"))
        if not source_hr_files:
            raise FileNotFoundError(SOURCE_DATASET / split / "HR_Data")

        n_hr = n_lr = 0
        for src_hr in source_hr_files:
            match = NAME_RE.match(src_hr.name)
            if match is None:
                raise ValueError(f"Unexpected Ti64 HR filename: {src_hr.name}")
            axis = match.group("axis").lower()
            block_id = match.group("id")
            hr_name = f"{dataset_name(scale)}_{split_lower}_hr_{axis}_block_{block_id}.npy"
            lr_name = f"{dataset_name(scale)}_{split_lower}_lr_{axis}_block_{block_id}.npy"
            dst_hr = hr_out / hr_name
            dst_lr = lr_out / lr_name
            safe_symlink(src_hr.resolve(), dst_hr)
            n_hr += 1
            if not dst_lr.exists():
                hr = np.load(src_hr, mmap_mode="r")
                lr = np.asarray(hr[::scale, ::scale, :], dtype=np.float32)
                np.save(dst_lr, lr)
            n_lr += 1

        counts[split] = {"hr": n_hr, "lr": n_lr, "org": 0}
        splits[split] = {
            "HR_glob": str(hr_out / "*.npy"),
            "LR_glob": str(lr_out / "*.npy"),
        }

    source_info = read_json(SOURCE_DATASET / "dataset_info.json")
    write_json(
        out_root / "dataset_info.json",
        {
            "dataset": dataset_name(scale),
            "patch_shape": source_info.get("patch_shape"),
            "scale": int(scale),
            "symmetry": "D6h",
            "source_dataset": str(SOURCE_DATASET),
            "construction": f"HR symlinks from Ti64 x4 dataset; LR generated as HR[::{scale}, ::{scale}].",
            "counts": counts,
            "splits": splits,
        },
    )
    return out_root


def strip_run_specific(cfg: dict[str, Any]) -> None:
    for key in (
        "checkpoints_dir",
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
        "expected_trainable_params",
    ):
        cfg.pop(key, None)


def patch_common(cfg: dict[str, Any], scale: int, dataset_root: Path, source_config: Path, exp_dir: Path) -> dict[str, Any]:
    cfg = deepcopy(cfg)
    strip_run_specific(cfg)
    cfg["dataset_root"] = str(dataset_root)
    cfg["scale"] = [int(scale), int(scale)]
    cfg["upsample_factor"] = [int(scale), int(scale)]
    cfg["seed"] = SEED
    cfg["symmetry_group"] = "D6h"
    cfg["symmetry"] = "D6h"
    cfg["crystal"] = "hcp"
    cfg["save_every"] = 0
    cfg["viz_every"] = 0
    cfg["save_last_checkpoint"] = False
    cfg["save_epoch_checkpoints"] = False
    cfg["final_viz"] = False
    cfg["plot_loss_curves"] = True
    cfg.setdefault("logging", {})
    cfg["logging"]["tensorboard"] = False
    cfg["logging"]["save_best_only"] = True
    cfg["ti64_dic_scaling_seed42"] = {
        "source_config": str(source_config),
        "source_4x4_dataset": str(SOURCE_DATASET),
        "dataset_root": str(dataset_root),
        "scale": [int(scale), int(scale)],
        "exp_dir": str(exp_dir),
    }
    return cfg


def baseline_config(method: dict[str, Any], scale: int, dataset_root: Path, exp_dir: Path) -> dict[str, Any]:
    source_config = BASELINE_SOURCE / str(method["source"]) / "config.json"
    if not source_config.exists():
        raise FileNotFoundError(source_config)
    cfg = patch_common(read_json(source_config), scale, dataset_root, source_config, exp_dir)
    cfg["method_name"] = method["name"]
    if method["kind"] == "atindama":
        cfg["task"] = f"periodic_{scale}x{scale}_inpainting"
    return cfg


def ocrp_config(scale: int, dataset_root: Path, exp_dir: Path) -> dict[str, Any]:
    source_config = OCRP_SOURCE / "config_new.json"
    if not source_config.exists():
        raise FileNotFoundError(source_config)
    cfg = patch_common(read_json(source_config), scale, dataset_root, source_config, exp_dir)
    cfg["model"] = dict(cfg.get("model", {}))
    cfg["model"]["type"] = "iso_embedding_ocrp"
    cfg["model"]["model_module"] = "models.SR_4x4_from_4x1_ocrp_anchorless"
    cfg["model"]["model_class"] = f"IsoEmbedding{scale}x{scale}FromSROCRP"
    legacy_scale_cfg = read_json(
        ROOT / f"experiments/Ti_Al_1pct/iso_embedding_{scale}x{scale}_ocrp_01/config_new.json"
    )
    for key in (
        "batch_size",
        "eval_batch_size",
        "min_free_cuda_gb",
        "ocrp_router_chunk_size",
        "ocrp_proposal_chunk_size",
        "ocrp_proposal_token_chunk_size",
    ):
        if key in legacy_scale_cfg:
            cfg[key] = legacy_scale_cfg[key]
    cfg["ti64_dic_scaling_seed42"]["source_ocrp_recipe"] = "Ti64_DIC full-train 4x4 OCRP-w5-local seed42"
    return cfg


def train_command(run: dict[str, Any]) -> str:
    exp_dir = Path(run["exp_dir"])
    gpu = str(run["gpu"])
    if run["kind"] == "atindama":
        parts = [
            PYTHON,
            ROOT / "training/train_atindama_inpainting.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config.json",
            "--gpu",
            gpu,
        ]
    elif run["kind"] == "ocrp":
        parts = [
            PYTHON,
            ROOT / "training/train_iso_embedding_ocrp.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config_new.json",
            "--gpu_ids",
            gpu,
        ]
    else:
        parts = [
            PYTHON,
            ROOT / "training/train_jangid_baseline.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config.json",
            "--skip_viz",
            "--gpu",
            gpu,
        ]
    return shell_join(parts)


def infer_command(run: dict[str, Any]) -> str:
    exp_dir = Path(run["exp_dir"])
    out_dir = exp_dir / "inference/test_best"
    gpu = str(run["gpu"])
    if run["kind"] == "atindama":
        parts = [
            PYTHON,
            ROOT / "inference/infer_atindama_inpainting.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config.json",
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
    elif run["kind"] == "ocrp":
        parts = [
            PYTHON,
            ROOT / "inference/infer_iso_embedding_sr_attn.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config_new.json",
            "--checkpoint",
            "best_model.pt",
            "--split",
            "Test",
            "--out_dir",
            out_dir,
            "--skip_ipf",
            "--gpu_ids",
            gpu,
        ]
    else:
        parts = [
            PYTHON,
            ROOT / "inference/infer_jangid_baseline.py",
            "--exp_dir",
            exp_dir,
            "--config",
            "config.json",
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
        "NUMBA_CACHE_DIR=/tmp/numba "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    )


def build_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    gpu_load = {gpu: 0 for gpu in GPUS}
    for scale in SCALES:
        dataset_root = build_scale_dataset(scale)
        for method in METHODS:
            gpu = min(GPUS, key=lambda item: gpu_load[item])
            gpu_load[gpu] += int(method["weight"])
            exp_dir = EXP_ROOT / f"{method['slug']}_x{scale}_s42"
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
            if method["kind"] == "ocrp":
                cfg_path = exp_dir / "config_new.json"
                write_json(cfg_path, ocrp_config(scale, dataset_root, exp_dir))
            else:
                cfg_path = exp_dir / "config.json"
                write_json(cfg_path, baseline_config(method, scale, dataset_root, exp_dir))
            for status_name, default in (("STATUS", "PENDING\n"), ("ISTATUS", "IPENDING\n")):
                status_path = exp_dir / status_name
                if not status_path.exists():
                    status_path.write_text(default, encoding="utf-8")
            runs.append(
                {
                    "material": "Ti64_DIC_Mclean_full_Train",
                    "method": method["name"],
                    "slug": method["slug"],
                    "kind": method["kind"],
                    "scale": f"{scale}x{scale}",
                    "scale_int": int(scale),
                    "gpu": int(gpu),
                    "exp_dir": str(exp_dir),
                    "config_path": str(cfg_path),
                    "checkpoint": str(exp_dir / "checkpoints/best_model.pt"),
                    "inference_dir": str(exp_dir / "inference/test_best"),
                    "summary": str(exp_dir / "inference/test_best/summary.json"),
                }
            )
    return runs


def write_worker(path: Path, gpu: int, runs: list[dict[str, Any]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(ROOT))}",
        f"echo \"[$(date)] Ti64 scaling worker GPU {gpu} starting {len(runs)} runs\"",
    ]
    for run in runs:
        exp_dir = Path(run["exp_dir"])
        summary = exp_dir / "inference/test_best/summary.json"
        best_model = exp_dir / "checkpoints/best_model.pt"
        status = exp_dir / "STATUS"
        istatus = exp_dir / "ISTATUS"
        train_log = exp_dir / "logs/train_scaling_seed42.log"
        infer_log = exp_dir / "logs/infer_test_best_scaling_seed42.log"
        label = f"{run['method']} {run['scale']}"
        lines.extend(
            [
                f"echo \"[$(date)] === {label} ===\"",
                f"mkdir -p {shlex.quote(str(exp_dir / 'logs'))}",
                f"if [[ -f {shlex.quote(str(summary))} ]]; then",
                f"  echo DONE > {shlex.quote(str(status))}",
                f"  echo IDONE > {shlex.quote(str(istatus))}",
                f"  echo \"[$(date)] {label}: summary exists; skipping.\"",
                "else",
                f"  if [[ ! -f {shlex.quote(str(best_model))} ]]; then",
                f"    echo RUNNING > {shlex.quote(str(status))}",
                f"    echo \"[$(date)] {label}: training on GPU {gpu}\"",
                f"    {env_prefix(gpu)} {train_command(run)} > {shlex.quote(str(train_log))} 2>&1",
                f"    echo TRAIN_DONE > {shlex.quote(str(status))}",
                "  else",
                f"    echo \"[$(date)] {label}: best checkpoint exists; skipping training.\"",
                "  fi",
                f"  echo IRUNNING > {shlex.quote(str(istatus))}",
                f"  echo \"[$(date)] {label}: inference on GPU {gpu}\"",
                f"  {env_prefix(gpu)} {infer_command(run)} > {shlex.quote(str(infer_log))} 2>&1",
                f"  echo IDONE > {shlex.quote(str(istatus))}",
                f"  echo DONE > {shlex.quote(str(status))}",
                "fi",
                "",
            ]
        )
    lines.extend(
        [
            f"touch {shlex.quote(str(path.with_suffix('.done')))}",
            f"echo \"[$(date)] Ti64 scaling worker GPU {gpu} done\"",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    make_executable(path)


def write_launcher(manifest: dict[str, Any], session_prefix: str) -> Path:
    launcher = LAUNCH_ROOT / "launch_ti64_dic_scaling_seed42_tmux.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for worker in manifest["workers"]:
        session = f"{session_prefix}_g{worker['gpu']}"
        lines.append(
            f"if ! tmux has-session -t {shlex.quote(session)} 2>/dev/null; then "
            f"tmux new-session -d -s {shlex.quote(session)} {shlex.quote(worker['script'])}; fi"
        )
    launcher.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    parser.add_argument("--session-prefix", default="ti64_scale42")
    args = parser.parse_args()

    LAUNCH_ROOT.mkdir(parents=True, exist_ok=True)
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    runs = build_runs()

    by_gpu = {gpu: [] for gpu in GPUS}
    for run in runs:
        by_gpu[int(run["gpu"])].append(run)

    workers = []
    for gpu, gpu_runs in sorted(by_gpu.items()):
        script = LAUNCH_ROOT / f"ti64_dic_scaling_seed42_gpu{gpu}.sh"
        write_worker(script, gpu, gpu_runs)
        workers.append(
            {
                "gpu": int(gpu),
                "script": str(script),
                "n_runs": len(gpu_runs),
                "runs": [f"{run['method']} {run['scale']}" for run in gpu_runs],
            }
        )

    manifest = {
        "experiment": "Ti64_DIC_Mclean_full_Train_seed42_x2_x8_scaling_all_methods",
        "source_dataset": str(SOURCE_DATASET),
        "exp_root": str(EXP_ROOT),
        "dataset_roots": {f"x{scale}": str(DATA_ROOT / dataset_name(scale)) for scale in SCALES},
        "scales": list(SCALES),
        "seed": SEED,
        "gpus": list(GPUS),
        "methods": json_safe(METHODS),
        "runs": runs,
        "workers": workers,
    }
    manifest_path = EXP_ROOT / "manifest.json"
    write_json(manifest_path, manifest)
    launcher = write_launcher(manifest, args.session_prefix)

    print(f"Prepared Ti64 DIC scaling runs: {EXP_ROOT}")
    print(f"Manifest: {manifest_path}")
    print(f"Launcher: {launcher}")
    for worker in workers:
        print(f"GPU {worker['gpu']}: {', '.join(worker['runs'])}")

    if args.launch:
        launch(manifest, args.session_prefix)


if __name__ == "__main__":
    main()
