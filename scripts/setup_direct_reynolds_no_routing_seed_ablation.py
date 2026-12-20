#!/usr/bin/env python3
"""Prepare five-seed no-routing ablations for the current direct-Reynolds runs."""

from __future__ import annotations

import json
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/data/home/umang/miniconda3/envs/material/bin/python"
SEEDS = [42, 43, 44, 45, 46]
GPUS = list(range(8))

MATERIALS = {
    "IN718": {
        "full_root": ROOT / "experiments/IN718/direct_reynolds_isometric_seed_runs",
        "full_prefix": "ocrp_direct_reynolds_isometric_l4",
        "out_root": ROOT / "experiments/IN718/direct_reynolds_isometric_no_routing_seed_runs",
        "out_prefix": "ocrp_direct_reynolds_isometric_l4_no_routing",
        "symmetry": "O",
        "task_prefix": "IN718 4x4",
        "mpl": "matplotlib-no-routing-in718",
        "estimate": 3.2,
    },
    "Ti64": {
        "full_root": ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs",
        "full_prefix": "ocrp_direct_reynolds_isometric_l6_w5local",
        "out_root": ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/no_routing_seed_runs",
        "out_prefix": "ocrp_direct_reynolds_isometric_l6_w5local_no_routing",
        "symmetry": "D6",
        "task_prefix": "Ti-6Al-4V 4x4",
        "mpl": "matplotlib-no-routing-ti64",
        "estimate": 3.5,
    },
}

MODES = {
    "bicubic": {
        "model_class": "IsoEmbedding4x4NoRoutingBicubic",
        "label": "SG-SRAN no-routing bicubic",
    },
    "nearest": {
        "model_class": "IsoEmbedding4x4NoRoutingNN",
        "label": "SG-SRAN no-routing nearest",
    },
}

OUT_DIR = ROOT / "analysis/out/no_routing_seed_ablation_20260723"
LAUNCH_ROOT = ROOT / "experiments/direct_reynolds_no_routing_seed_ablation/_launch"


def make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def full_dir(spec: dict, seed: int) -> Path:
    return spec["full_root"] / f"{spec['full_prefix']}_s{seed}"


def exp_dir(spec: dict, mode: str, seed: int) -> Path:
    return spec["out_root"] / f"{spec['out_prefix']}_{mode}_s{seed}"


def make_config(base_cfg: dict, seed: int, mode: str) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    cfg.pop("checkpoints_dir", None)
    cfg["seed"] = int(seed)
    cfg["save_every"] = 0
    cfg["viz_every"] = 0
    cfg["final_viz"] = False
    cfg["plot_loss_curves"] = False
    cfg["save_last_checkpoint"] = False
    cfg["save_epoch_checkpoints"] = False
    cfg["print_model_summary"] = False
    logging_cfg = dict(cfg.get("logging", {}))
    logging_cfg["tensorboard"] = False
    logging_cfg["save_best_only"] = True
    cfg["logging"] = logging_cfg
    cfg["model"] = {
        "type": "iso_embedding_no_routing",
        "model_module": "models.SR_4x4_no_routing",
        "model_class": MODES[mode]["model_class"],
    }
    cfg["ablation"] = {
        "name": "no_routing",
        "mode": mode,
        "changed_component": "routed_patch_upsampler_only",
        "kept_components": [
            "direct_reynolds_encoder",
            "lr_refinement_convolution",
            "hr_refinement_convolutions",
            "dictionary_decoder",
        ],
    }
    return cfg


def write_run_script(path: Path, material: str, mode: str, seed: int, mpl: str) -> None:
    rel = path.relative_to(ROOT)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {ROOT}",
        'GPU_ID="${1:-0}"',
        f'EXP_DIR="{rel}"',
        'mkdir -p "$EXP_DIR/logs"',
        'export CUDA_VISIBLE_DEVICES="$GPU_ID"',
        f"export MPLCONFIGDIR=/tmp/{mpl}-{mode}-s{seed}",
        'export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"',
        'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"',
        'mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"',
        f'echo "[train] {material} {mode} s{seed} on gpu ${{GPU_ID}}"',
        f"{PYTHON} training/train_iso_embedding_ocrp.py \\",
        '  --exp_dir "$EXP_DIR" \\',
        "  --config config_new.json \\",
        '  --gpu_ids "$GPU_ID"',
        "",
    ]
    script = path / "run.sh"
    script.write_text("\n".join(lines), encoding="utf-8")
    make_executable(script)


def setup_dirs() -> list[dict]:
    jobs: list[dict] = []
    for material, spec in MATERIALS.items():
        for mode in MODES:
            for seed in SEEDS:
                base = full_dir(spec, seed) / "config_new.json"
                if not base.exists():
                    raise FileNotFoundError(base)
                out = exp_dir(spec, mode, seed)
                out.mkdir(parents=True, exist_ok=True)
                (out / "logs").mkdir(exist_ok=True)
                (out / "checkpoints").mkdir(exist_ok=True)
                base_cfg = json.loads(base.read_text(encoding="utf-8"))
                write_json(out / "config_new.json", make_config(base_cfg, seed, mode))
                write_run_script(out, material, mode, seed, spec["mpl"])
                for status_name in ("STATUS", "ISTATUS", "ESTATUS"):
                    status = out / status_name
                    if not status.exists():
                        status.write_text("PENDING\n", encoding="utf-8")
                jobs.append(
                    {
                        "material": material,
                        "mode": mode,
                        "seed": seed,
                        "exp_dir": out,
                        "symmetry": spec["symmetry"],
                        "task": f"{spec['task_prefix']} no-routing {mode}",
                        "label": MODES[mode]["label"],
                        "estimate": spec["estimate"],
                    }
                )
    return jobs


def distribute(jobs: list[dict]) -> dict[int, list[dict]]:
    queues = {gpu: [] for gpu in GPUS}
    loads = {gpu: 0.0 for gpu in GPUS}
    for job in sorted(jobs, key=lambda j: j["estimate"], reverse=True):
        gpu = min(GPUS, key=lambda g: loads[g])
        queues[gpu].append(job)
        loads[gpu] += float(job["estimate"])
    return queues


def write_train_launch(queues: dict[int, list[dict]]) -> list[Path]:
    scripts: list[Path] = []
    for gpu, queue in queues.items():
        path = LAUNCH_ROOT / f"train_gpu{gpu}.sh"
        lines = ["#!/usr/bin/env bash", "set -u", f"cd {ROOT}", ""]
        for job in queue:
            rel = job["exp_dir"].relative_to(ROOT)
            lines.extend(
                [
                    f'if [ "$(cat {rel}/STATUS 2>/dev/null)" = DONE ]; then',
                    f'  echo "SKIP train {job["material"]} {job["mode"]} s{job["seed"]}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] TRAIN {job["material"]} {job["mode"]} s{job["seed"]} gpu{gpu}"',
                    f'  bash {rel}/run.sh {gpu} > {rel}/logs/train.log 2>&1 '
                    f'&& echo DONE > {rel}/STATUS || echo FAILED > {rel}/STATUS',
                    "fi",
                    "",
                ]
            )
        path.write_text("\n".join(lines), encoding="utf-8")
        make_executable(path)
        scripts.append(path)
    return scripts


def write_infer_launch(queues: dict[int, list[dict]]) -> list[Path]:
    scripts: list[Path] = []
    for gpu, queue in queues.items():
        path = LAUNCH_ROOT / f"infer_gpu{gpu}.sh"
        lines = ["#!/usr/bin/env bash", "set -u", f"cd {ROOT}", ""]
        for job in queue:
            rel = job["exp_dir"].relative_to(ROOT)
            out_dir = rel / "inference/test_best"
            lines.extend(
                [
                    f'if [ "$(cat {rel}/ISTATUS 2>/dev/null)" = IDONE ]; then',
                    f'  echo "SKIP infer {job["material"]} {job["mode"]} s{job["seed"]}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] INFER {job["material"]} {job["mode"]} s{job["seed"]} gpu{gpu}"',
                    f"  {PYTHON} -m inference.infer_iso_embedding_sr_attn "
                    f"--exp_dir {rel} --config config_new.json --checkpoint best_model.pt "
                    f"--split Test --out_dir {out_dir} --gpu_ids {gpu} --skip_ipf "
                    f"> {rel}/logs/infer_test_best.log 2>&1 "
                    f"&& echo IDONE > {rel}/ISTATUS || echo IFAILED > {rel}/ISTATUS",
                    "fi",
                    "",
                ]
            )
        path.write_text("\n".join(lines), encoding="utf-8")
        make_executable(path)
        scripts.append(path)
    return scripts


def write_eval_launch(queues: dict[int, list[dict]]) -> list[Path]:
    scripts: list[Path] = []
    for gpu, queue in queues.items():
        path = LAUNCH_ROOT / f"eval_gpu{gpu}.sh"
        lines = ["#!/usr/bin/env bash", "set -u", f"cd {ROOT}", ""]
        for job in queue:
            rel = job["exp_dir"].relative_to(ROOT)
            stem = f'{job["material"]}_{job["mode"]}_s{job["seed"]}'
            out_json = OUT_DIR / f"{stem}.json"
            out_csv = OUT_DIR / f"{stem}.csv"
            lines.extend(
                [
                    f'if [ "$(cat {rel}/ESTATUS 2>/dev/null)" = EDONE ]; then',
                    f'  echo "SKIP eval {job["material"]} {job["mode"]} s{job["seed"]}"',
                    "else",
                    f'  echo "[$(date +%F_%T)] EVAL {job["material"]} {job["mode"]} s{job["seed"]} gpu{gpu}"',
                    f"  {PYTHON} analysis/evaluate_single_sgsran_summary.py "
                    f"--summary {rel}/inference/test_best/summary.json "
                    f"--label '{job['label']}' --task '{job['task']}' "
                    f"--symmetry {job['symmetry']} --device cuda:0 --composition-device cuda:0 "
                    f"--chunk-centers 8192 --out-json {out_json.relative_to(ROOT)} "
                    f"--out-csv {out_csv.relative_to(ROOT)} "
                    f"> {rel}/logs/eval_test_best.log 2>&1 "
                    f"&& echo EDONE > {rel}/ESTATUS || echo EFAILED > {rel}/ESTATUS",
                    "fi",
                    "",
                ]
            )
        path.write_text("\n".join(lines), encoding="utf-8")
        make_executable(path)
        scripts.append(path)
    return scripts


def status_paths(jobs: list[dict], kind: str) -> list[Path]:
    return [job["exp_dir"] / kind for job in jobs]


def write_master(jobs: list[dict], train_scripts: list[Path], infer_scripts: list[Path], eval_scripts: list[Path]) -> Path:
    LAUNCH_ROOT.mkdir(parents=True, exist_ok=True)
    master = LAUNCH_ROOT / "run_train_infer_eval.sh"
    train_jobs = " ".join(str(p.relative_to(ROOT)) for p in train_scripts)
    infer_jobs = " ".join(str(p.relative_to(ROOT)) for p in infer_scripts)
    eval_jobs = " ".join(str(p.relative_to(ROOT)) for p in eval_scripts)
    train_status = " ".join(str(p.relative_to(ROOT)) for p in status_paths(jobs, "STATUS"))
    infer_status = " ".join(str(p.relative_to(ROOT)) for p in status_paths(jobs, "ISTATUS"))
    eval_status = " ".join(str(p.relative_to(ROOT)) for p in status_paths(jobs, "ESTATUS"))
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {ROOT}",
        f"TRAIN_JOBS=({train_jobs})",
        f"INFER_JOBS=({infer_jobs})",
        f"EVAL_JOBS=({eval_jobs})",
        f"TRAIN_STATUS=({train_status})",
        f"INFER_STATUS=({infer_status})",
        f"EVAL_STATUS=({eval_status})",
        "",
        "echo '[no-routing] training missing runs'",
        "pids=()",
        'for job in "${TRAIN_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
        'for pid in "${pids[@]}"; do wait "$pid"; done',
        'for st in "${TRAIN_STATUS[@]}"; do',
        '  if [ "$(cat "$st" 2>/dev/null)" != DONE ]; then echo "[no-routing] failed train status: $st"; exit 1; fi',
        "done",
        "",
        "echo '[no-routing] running test inference'",
        "pids=()",
        'for job in "${INFER_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
        'for pid in "${pids[@]}"; do wait "$pid"; done',
        'for st in "${INFER_STATUS[@]}"; do',
        '  if [ "$(cat "$st" 2>/dev/null)" != IDONE ]; then echo "[no-routing] failed infer status: $st"; exit 1; fi',
        "done",
        "",
        "echo '[no-routing] evaluating metrics'",
        "mkdir -p " + str(OUT_DIR.relative_to(ROOT)),
        "pids=()",
        'for job in "${EVAL_JOBS[@]}"; do bash "$job" > "$job.log" 2>&1 & pids+=("$!"); done',
        'for pid in "${pids[@]}"; do wait "$pid"; done',
        'for st in "${EVAL_STATUS[@]}"; do',
        '  if [ "$(cat "$st" 2>/dev/null)" != EDONE ]; then echo "[no-routing] failed eval status: $st"; exit 1; fi',
        "done",
        "",
        f"{PYTHON} analysis/aggregate_no_routing_seed_ablation.py --input-dir {OUT_DIR.relative_to(ROOT)}",
        "echo '[no-routing] done'",
        "",
    ]
    master.write_text("\n".join(lines), encoding="utf-8")
    make_executable(master)
    return master


def write_manifest(jobs: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_by": Path(__file__).relative_to(ROOT).as_posix(),
        "description": "Five-seed no-routing ablation for current direct-Reynolds SG-SRAN configs. Not integrated into paper tables.",
        "jobs": [
            {
                **{k: v for k, v in job.items() if k != "estimate"},
                "exp_dir": str(job["exp_dir"].relative_to(ROOT)),
                "summary": str((job["exp_dir"] / "inference/test_best/summary.json").relative_to(ROOT)),
            }
            for job in jobs
        ],
    }
    write_json(OUT_DIR / "manifest.json", payload)


def main() -> None:
    LAUNCH_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = setup_dirs()
    queues = distribute(jobs)
    train_scripts = write_train_launch(queues)
    infer_scripts = write_infer_launch(queues)
    eval_scripts = write_eval_launch(queues)
    master = write_master(jobs, train_scripts, infer_scripts, eval_scripts)
    write_manifest(jobs)
    print(f"Prepared {len(jobs)} no-routing jobs.")
    print(f"Master: {master.relative_to(ROOT)}")
    print(f"Output metrics: {OUT_DIR.relative_to(ROOT)}")
    for gpu, queue in queues.items():
        desc = ", ".join(f"{j['material']} {j['mode']} s{j['seed']}" for j in queue) or "-"
        print(f"  gpu{gpu}: {desc}")


if __name__ == "__main__":
    main()
