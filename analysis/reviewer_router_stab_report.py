#!/usr/bin/env python3
"""Router-stabilisation test (IN718 C1, seed 42). Waits for the variant runs to finish, compares
validation curves with the control (the C1 source run's history), then scores each variant's
best-validation checkpoint on the test set. Selection is by validation loss only; test numbers are
reported for every variant. Output: analysis/out/reviewer_router_stab/summary.md and report.log."""
import json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/out/reviewer_router_stab"; OUT.mkdir(parents=True, exist_ok=True)
PY = "/data/home/umang/miniconda3/envs/material/bin/python"
CONTROL = "experiments/reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s42"
VARIANTS = ["routerlr01_s42", "freeze13_s42", "short30_s42"]
RD = "experiments/reviewer_router_stab/IN718"
CONTROL_TEST = (2.5813, 0.6694, 3.4386, 0.6508)  # best ep13 / final ep150, analysis/reviewer_best_vs_last_ckpt.py


def log(m):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {m}"; print(line, flush=True)
    open(OUT / "report.log", "a").write(line + "\n")


def done(r):
    f = ROOT / RD / r / "train.out"
    return f.exists() and "Best val loss" in f.read_bytes()[-6000:].decode(errors="ignore")


def alive(r):
    return bool(subprocess.run(["pgrep", "-f", f"exp_dir {RD}/{r} "], capture_output=True, text=True).stdout.strip())


def curve(d, upto=None):
    v = json.load(open(ROOT / d / "checkpoints/history.json"))["val"]
    v = v[:upto] if upto else v
    b = min(range(len(v)), key=lambda i: v[i])
    return dict(n=len(v), best=v[b], best_ep=b + 1, end=v[-1], ratio=v[-1] / v[b])


log("report start")
while not all(done(r) or not alive(r) for r in VARIANTS):
    time.sleep(300)
log("all variants stopped: " + ", ".join(f"{r}={'done' if done(r) else 'DIED'}" for r in VARIANTS))
rows = []
for r in VARIANTS:
    if not done(r):
        rows.append((r, None, None)); continue
    c = curve(f"{RD}/{r}")
    res = subprocess.run([PY, "analysis/reviewer_best_vs_last_ckpt.py", "fcc_in718", f"{RD}/{r}", "best_model.pt"],
                         cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("SCORE_GPU", "1")),
                         capture_output=True, text=True)
    t = [l for l in res.stdout.splitlines() if l.startswith("RESULT")]
    log(f"{r}: val {c} | test {t[-1] if t else 'SCORE FAILED: ' + res.stderr[-800:]}")
    rows.append((r, c, t[-1] if t else None))
ctl60, ctl = curve(CONTROL, 60), curve(CONTROL)
L = ["# Router stabilisation test, IN718 C1, seed 42", "", f"Updated {datetime.now():%Y-%m-%d %H:%M}.",
     "Selection rule (set before results): lowest best validation loss; stability = last val / best val.", "",
     "| Run | Epochs run | Best val loss | Best epoch | Last/best val | Test mean err (best ckpt) | Test F1 |", "|---|---|---|---|---|---|---|",
     f"| control (first 60 ep of C1 run) | 60 | {ctl60['best']:.4e} | {ctl60['best_ep']} | {ctl60['ratio']:.2f} | | |",
     f"| control (full C1 run) | 150 | {ctl['best']:.4e} | {ctl['best_ep']} | {ctl['ratio']:.2f} | {CONTROL_TEST[0]:.3f} | {CONTROL_TEST[1]:.3f} |"]
for r, c, t in rows:
    if c is None:
        L.append(f"| {r} | DIED | | | | | |"); continue
    err = f1 = ""
    if t:
        kv = dict(x.split("=") for x in t.split() if "=" in x); err, f1 = f"{float(kv['mean_err']):.3f}", f"{float(kv['F1']):.3f}"
    L.append(f"| {r} | {c['n']} | {c['best']:.4e} | {c['best_ep']} | {c['ratio']:.2f} | {err} | {f1} |")
(OUT / "summary.md").write_text("\n".join(L) + "\n")
(OUT / "DONE").write_text(datetime.now().isoformat())
log("summary written")
