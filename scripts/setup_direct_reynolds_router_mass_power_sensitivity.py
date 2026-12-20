#!/usr/bin/env python3
"""Prepare IN718 router mass-power sensitivity runs from the current config."""

from __future__ import annotations

import json
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/data/home/umang/miniconda3/envs/material/bin/python"
BASE_EXP = ROOT / "experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42"
OUT_ROOT = ROOT / "experiments/IN718/direct_reynolds_isometric_mass_power_sensitivity"
OUT_DIR = ROOT / "analysis/out/router_mass_power_sensitivity_20260723"
LAUNCH_ROOT = ROOT / "experiments/direct_reynolds_router_mass_power_sensitivity/_launch"
SEED = 42
JOBS = [
    ("mass_power_0p0", 0.0, 0),
    ("mass_power_0p5", 0.5, 1),
    ("mass_power_1p0", 1.0, 2),
]


def make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def exp_dir(name: str) -> Path:
    return OUT_ROOT / f"ocrp_direct_reynolds_isometric_l4_{name}_s{SEED}"


def make_config(base_cfg: dict, name: str, value: float) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    cfg.pop("checkpoints_dir", None)
    cfg["seed"] = SEED
    cfg["save_every"] = 0
    cfg["viz_every"] = 0
    cfg["final_viz"] = False
    cfg["plot_loss_curves"] = False
    cfg["save_last_checkpoint"] = False
    cfg["save_epoch_checkpoints"] = False
    cfg["print_model_summary"] = False
    cfg["ocrp_router_slot_mass_power"] = float(value)
    logging_cfg = dict(cfg.get("logging", {}))
    logging_cfg["tensorboard"] = False
    logging_cfg["save_best_only"] = True
    cfg["logging"] = logging_cfg
    cfg["sensitivity"] = {
        "name": "router_slot_mass_power",
        "variant": name,
        "value": float(value),
        "base_experiment": str(BASE_EXP),
        "baseline_value": 0.25,
        "note": "Single-axis sensitivity; not integrated into manuscript tables.",
    }
    return cfg


def write_run_script(edir: Path, name: str, value: float) -> None:
    rel = edir.relative_to(ROOT)
    path = edir / "run.sh"
    path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"cd {ROOT}",
                'GPU_ID="${1:-0}"',
                f'EXP_DIR="{rel}"',
                'mkdir -p "$EXP_DIR/logs"',
                'export CUDA_VISIBLE_DEVICES="$GPU_ID"',
                f"export MPLCONFIGDIR=/tmp/matplotlib-router-mass-power-{name}",
                'export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"',
                'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"',
                'mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"',
                f'echo "[train] router mass-power {value} on gpu ${{GPU_ID}}"',
                f"{PYTHON} training/train_iso_embedding_ocrp.py \\",
                '  --exp_dir "$EXP_DIR" \\',
                "  --config config_new.json \\",
                '  --gpu_ids "$GPU_ID"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    make_executable(path)


def setup_dirs() -> list[dict]:
    base_cfg = json.loads((BASE_EXP / "config_new.json").read_text(encoding="utf-8"))
    jobs = []
    for name, value, gpu in JOBS:
        edir = exp_dir(name)
        (edir / "logs").mkdir(parents=True, exist_ok=True)
        (edir / "checkpoints").mkdir(exist_ok=True)
        write_json(edir / "config_new.json", make_config(base_cfg, name, value))
        write_run_script(edir, name, value)
        for status_name in ("STATUS", "ISTATUS", "ESTATUS"):
            status = edir / status_name
            if not status.exists():
                status.write_text("PENDING\n", encoding="utf-8")
        jobs.append({"name": name, "value": value, "gpu": gpu, "exp_dir": edir})
    return jobs


def write_launchers(jobs: list[dict]) -> Path:
    LAUNCH_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_scripts = []
    infer_scripts = []
    eval_scripts = []
    statuses = []
    istatuses = []
    estatuses = []

    for job in jobs:
        name = job["name"]
        value = job["value"]
        gpu = int(job["gpu"])
        rel = job["exp_dir"].relative_to(ROOT)
        statuses.append(rel / "STATUS")
        istatuses.append(rel / "ISTATUS")
        estatuses.append(rel / "ESTATUS")

        train_path = LAUNCH_ROOT / f"train_{name}_gpu{gpu}.sh"
        train_path.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -u",
                    f"cd {ROOT}",
                    f'if [ "$(cat {rel}/STATUS 2>/dev/null)" = DONE ]; then',
                    f'  echo "SKIP train {name}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] TRAIN {name} gpu{gpu}"',
                    f'  bash {rel}/run.sh {gpu} > {rel}/logs/train.log 2>&1 '
                    f'&& echo DONE > {rel}/STATUS || echo FAILED > {rel}/STATUS',
                    "fi",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        make_executable(train_path)
        train_scripts.append(train_path.relative_to(ROOT))

        infer_path = LAUNCH_ROOT / f"infer_{name}_gpu{gpu}.sh"
        out_dir = rel / "inference/test_best"
        infer_path.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -u",
                    f"cd {ROOT}",
                    f'if [ "$(cat {rel}/ISTATUS 2>/dev/null)" = IDONE ]; then',
                    f'  echo "SKIP infer {name}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] INFER {name} gpu{gpu}"',
                    f"  {PYTHON} -m inference.infer_iso_embedding_sr_attn "
                    f"--exp_dir {rel} --config config_new.json --checkpoint best_model.pt "
                    f"--split Test --out_dir {out_dir} --gpu_ids {gpu} --skip_ipf "
                    f"> {rel}/logs/infer_test_best.log 2>&1 "
                    f"&& echo IDONE > {rel}/ISTATUS || echo IFAILED > {rel}/ISTATUS",
                    "fi",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        make_executable(infer_path)
        infer_scripts.append(infer_path.relative_to(ROOT))

        eval_path = LAUNCH_ROOT / f"eval_{name}_gpu{gpu}.sh"
        eval_path.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -u",
                    f"cd {ROOT}",
                    f'if [ "$(cat {rel}/ESTATUS 2>/dev/null)" = EDONE ]; then',
                    f'  echo "SKIP eval {name}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] EVAL {name} gpu{gpu}"',
                    f"  {PYTHON} analysis/evaluate_single_sgsran_summary.py "
                    f"--summary {out_dir}/summary.json --label 'SG-SRAN mass-power {value}' "
                    f"--task 'IN718 4x4 router mass-power {value}' --symmetry O "
                    f"--device cuda:0 --composition-device cuda:0 --chunk-centers 8192 "
                    f"--out-json {OUT_DIR.relative_to(ROOT)}/metrics_{name}.json "
                    f"--out-csv {OUT_DIR.relative_to(ROOT)}/metrics_{name}.csv "
                    f"> {rel}/logs/eval_test_best.log 2>&1 "
                    f"&& echo EDONE > {rel}/ESTATUS || echo EFAILED > {rel}/ESTATUS",
                    "fi",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        make_executable(eval_path)
        eval_scripts.append(eval_path.relative_to(ROOT))

    master = LAUNCH_ROOT / "run_train_infer_eval.sh"
    master.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"cd {ROOT}",
                "TRAIN_JOBS=(" + " ".join(str(p) for p in train_scripts) + ")",
                "INFER_JOBS=(" + " ".join(str(p) for p in infer_scripts) + ")",
                "EVAL_JOBS=(" + " ".join(str(p) for p in eval_scripts) + ")",
                "TRAIN_STATUS=(" + " ".join(str(p) for p in statuses) + ")",
                "INFER_STATUS=(" + " ".join(str(p) for p in istatuses) + ")",
                "EVAL_STATUS=(" + " ".join(str(p) for p in estatuses) + ")",
                "",
                "echo '[mass-power] training sensitivity runs'",
                "pids=()",
                'for job in "${TRAIN_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
                'for pid in "${pids[@]}"; do wait "$pid"; done',
                'for st in "${TRAIN_STATUS[@]}"; do',
                '  if [ "$(cat "$st" 2>/dev/null)" != DONE ]; then echo "[mass-power] failed train status: $st"; exit 1; fi',
                "done",
                "",
                "echo '[mass-power] running inference'",
                "pids=()",
                'for job in "${INFER_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
                'for pid in "${pids[@]}"; do wait "$pid"; done',
                'for st in "${INFER_STATUS[@]}"; do',
                '  if [ "$(cat "$st" 2>/dev/null)" != IDONE ]; then echo "[mass-power] failed infer status: $st"; exit 1; fi',
                "done",
                "",
                "echo '[mass-power] evaluating'",
                "pids=()",
                'for job in "${EVAL_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
                'for pid in "${pids[@]}"; do wait "$pid"; done',
                'for st in "${EVAL_STATUS[@]}"; do',
                '  if [ "$(cat "$st" 2>/dev/null)" != EDONE ]; then echo "[mass-power] failed eval status: $st"; exit 1; fi',
                "done",
                "",
                "echo '[mass-power] done'",
                "",
            ]
        ),
        encoding="utf-8",
    )
    make_executable(master)

    wait = LAUNCH_ROOT / "wait_for_no_routing_then_run.sh"
    wait.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"cd {ROOT}",
                "while tmux has-session -t no_routing_ablation_20260723 2>/dev/null; do",
                "  echo \"[$(date +%F_%T)] waiting for no_routing_ablation_20260723\"",
                "  sleep 300",
                "done",
                f"bash {master.relative_to(ROOT)}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    make_executable(wait)
    return wait


def main() -> None:
    jobs = setup_dirs()
    wait = write_launchers(jobs)
    write_json(
        OUT_DIR / "manifest.json",
        {
            "description": "IN718 seed-42 router slot-mass-power sensitivity. Not integrated.",
            "base_experiment": str(BASE_EXP),
            "jobs": [
                {
                    "name": job["name"],
                    "value": job["value"],
                    "gpu": job["gpu"],
                    "exp_dir": str(job["exp_dir"]),
                }
                for job in jobs
            ],
            "wait_launcher": str(wait),
        },
    )
    print(f"Prepared {len(jobs)} mass-power sensitivity jobs.")
    print(f"Wait launcher: {wait.relative_to(ROOT)}")
    print(f"Outputs: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
