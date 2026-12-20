"""Shared paths and guards for the unified-IN718 (C1) regeneration driver.

Every script in analysis/reviewer_unified/ imports this module. Nothing here
writes outside OUT_ROOT (analysis/out/reviewer_unified_C1 -> /data3).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SEEDS = (42, 43, 44, 45, 46)

# Unified configuration C1 (5x5 window, 5 deg, Ti-6Al-4V conv block), IN718.
C1_BASE = ROOT / "experiments/reviewer_cluster_threshold/IN718"
UNIFIED = ROOT / "experiments/reviewer_unified_C1/IN718"
OUT_ROOT = ROOT / "analysis/out/reviewer_unified_C1"

# Published (submitted) IN718 SG-SRAN; read-only, used only for labelled comparisons.
PUB_IN718 = ROOT / "experiments/IN718/direct_reynolds_isometric_seed_runs"
TI64_S42 = (ROOT / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs"
            / "ocrp_direct_reynolds_isometric_l6_w5local_s42")

CONI_OLD = ROOT / "experiments/Zero_shot_performance_CoNi_x250/ocrp_direct_reynolds_isometric_l4_s42"
CONI_NEW = ROOT / "experiments/Zero_shot_performance_CoNi_x250/unified_C1_s42"
CONI_NEW_REAL = Path("/data3/umang/Reynolds-QSR_reviewer_runs/Zero_shot_performance_CoNi_x250/unified_C1_s42")

FULL_PANEL = ROOT / "analysis/out/reviewer_in718_w5c5_full_panel"
CURRENT_PAPER = ROOT / "Paper/Submit_version_all"


class NoResolvePath(type(Path())):
    """Path whose resolve() keeps the repo-relative symlinked form (several scripts call
    exp_dir.resolve().relative_to(ROOT), which fails for run dirs symlinked to /data3)."""

    def resolve(self, strict: bool = False):  # noqa: D401
        return self


def c1_run(seed: int = 42) -> Path:
    return C1_BASE / f"sgsran_w5_cluster5deg_ti64conv_s{seed}"


def c1_test_dir(seed: int = 42) -> Path:
    return c1_run(seed) / "inference/test_best"


def c1_sr_dir(seed: int = 42) -> Path:
    return c1_test_dir(seed) / "sr_quaternions"


def pub_run(seed: int = 42) -> Path:
    return PUB_IN718 / f"ocrp_direct_reynolds_isometric_l4_s{seed}"


def step_dir(step: str) -> Path:
    d = OUT_ROOT / step
    d.mkdir(parents=True, exist_ok=True)
    return d


def finished(exp: Path) -> bool:
    """Training finished = the trainer printed its final 'Best val loss' line."""
    out = exp / "train.out"
    if not out.exists():
        return False
    return "Best val loss" in out.read_bytes()[-4000:].decode(errors="ignore")


def require(*paths: Path, finished_runs: tuple[Path, ...] = ()) -> None:
    """Refuse to run (exit 3) if any input is missing or a training run is unfinished."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    unfinished = [str(r) for r in finished_runs if not finished(Path(r))]
    if missing or unfinished:
        msg = ["[reviewer_unified] inputs not ready; refusing to run."]
        msg += [f"  missing: {m}" for m in missing]
        msg += [f"  training not finished: {u}" for u in unfinished]
        print("\n".join(msg), file=sys.stderr, flush=True)
        raise SystemExit(3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_items(d: dict, prefix: str = ""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten_items(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    print(f"wrote {path}", flush=True)
