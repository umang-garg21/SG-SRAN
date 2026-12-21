#!/usr/bin/env python3
"""Watch the pending training-size runs (Reviewer 1, comment 6), score each as it finishes, keep a log.

Every --every seconds: classify each pending run as done (train.out/train_resume.out ends with
"Best val loss"), running (its training process is alive) or failed (neither). When new runs are
done, run reviewer_trainsize_score.py for that material (it skips rows already scored), then
rewrite summary.md with the comparison table. Exits, writing DONE, when no run is still running.

Outputs (analysis/out/reviewer_trainsize_score/): watch.log, status.json, summary.md, DONE.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from reviewer_trainsize_score import finished  # noqa: E402

PY = "/data/home/umang/miniconda3/envs/material/bin/python"
OUT = ROOT / "analysis/out/reviewer_trainsize_score"
RT = ROOT / "experiments/reviewer_trainsize"
KEY = {"IN718": "fcc_in718", "Ti64": "hcp_ti6al4v"}
PENDING = [f"{m}/rcan_train{p}pct_s42" for m in ("IN718", "Ti64") for p in (2, 1)] + [
    f"{m}/qedsr_train{p}pct_s42" for m in ("IN718", "Ti64") for p in (50, 25, 10, 5, 2, 1)]
PCTS = [100, 50, 25, 10, 5, 2, 1]
C1 = ROOT / "analysis/out/reviewer_unified_C1/u3_7_ed_table7_trainsize/fcc_in718_C1.json"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(OUT / "watch.log", "a") as f:
        f.write(line + "\n")


def alive(run: str) -> bool:
    r = subprocess.run(["pgrep", "-f", f"train_jangid_baseline --exp_dir experiments/reviewer_trainsize/{run} "],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def progress(run: str) -> str:
    out = RT / run / "train.out"
    if not out.exists():
        return "?"
    with open(out, "rb") as f:
        f.seek(max(0, out.stat().st_size - 4000))
        tail = f.read().decode(errors="ignore")
    m = re.findall(r"\[(\d+)/(\d+)\]", tail)
    return f"{m[-1][0]}/{m[-1][1]}" if m else "?"


def cleanup() -> None:
    """Keep only best_model.pt: drop per-epoch checkpoints everywhere, and last_checkpoint.pt once a
    run has finished and its process is gone (a running run keeps it for crash recovery)."""
    freed = 0
    for ck in RT.glob("*/*/checkpoints"):
        run = f"{ck.parent.parent.name}/{ck.parent.name}"
        doomed = list(ck.glob("epoch_*.pt"))
        last = ck / "last_checkpoint.pt"
        if last.exists() and finished(ck.parent) and not alive(run):
            doomed.append(last)
        for f in doomed:
            try:
                freed += f.stat().st_size
                f.unlink()
            except FileNotFoundError:
                pass
    if freed > 1e8:
        log(f"cleanup: freed {freed / 1e9:.1f} GB of non-best checkpoints")


def table() -> None:
    """Equal-step row per (material, method, pct); IN718 SG-SRAN from the C1 unified model."""
    lines = ["# Training-size sweep: mean error (deg) / Boundary F1, seed 42, equal optimizer steps", "",
             f"Updated {datetime.now():%Y-%m-%d %H:%M}. Blank = not finished.", ""]
    for mat, key in KEY.items():
        p = OUT / f"{key}.json"
        rows = json.loads(p.read_text()) if p.exists() else []
        if mat == "IN718" and C1.exists():
            rows = [r for r in rows if not r["method"].startswith("SG-SRAN")] + json.loads(C1.read_text())
        best: dict = {}
        for r in rows:
            meth = r["method"].replace(" eqsteps", "")
            if "seed" in meth:
                continue
            k = (meth, r["train_pct"])
            if k not in best or "eqsteps" in r["method"]:
                best[k] = r
        lines += [f"## {mat}", "", "| Method | " + " | ".join(f"{p}%" for p in PCTS) + " |",
                  "|---|" + "---|" * len(PCTS)]
        for meth in ("SG-SRAN", "RCAN", "QEDSR"):
            cells = [f"{best[(meth, p)]['mean_err_deg']:.2f} / {best[(meth, p)]['boundary_f1']:.3f}"
                     if (meth, p) in best else "" for p in PCTS]
            lines.append(f"| {meth} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=600)
    ap.add_argument("--gpu", default="5")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "DONE").unlink(missing_ok=True)
    scored: set[str] = set()
    log(f"watcher start, {len(PENDING)} runs")
    while True:
        status = {}
        for run in PENDING:
            status[run] = "done" if finished(RT / run) else ("running " + progress(run) if alive(run) else "FAILED")
        new = [r for r in PENDING if status[r] == "done" and r not in scored]
        for mat in KEY:
            if any(r.startswith(mat + "/") for r in new):
                log(f"scoring {KEY[mat]}: " + ", ".join(r for r in new if r.startswith(mat + "/")))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
                res = subprocess.run([PY, "analysis/reviewer_trainsize_score.py", KEY[mat]], cwd=ROOT, env=env,
                                     capture_output=True, text=True)
                for ln in res.stdout.splitlines():
                    if "{" in ln:
                        log("  " + ln)
                if res.returncode != 0:
                    log(f"  SCORER ERROR rc={res.returncode}: {res.stderr[-1500:]}")
                    continue
                scored.update(r for r in new if r.startswith(mat + "/"))
        for r in PENDING:
            if status[r] == "FAILED" and r not in scored:
                scored.add(r)
                log(f"FAILED (no process, not finished): {r}; see {RT / r / 'train.out'}")
        cleanup()
        table()
        (OUT / "status.json").write_text(json.dumps(status, indent=2))
        if not any(s.startswith("running") for s in status.values()) and all(r in scored for r in PENDING):
            log("all runs terminal; summary.md final")
            (OUT / "DONE").write_text(datetime.now().isoformat())
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
