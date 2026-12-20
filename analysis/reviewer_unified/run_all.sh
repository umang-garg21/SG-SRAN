#!/usr/bin/env bash
# Regenerate every manuscript item that depends on the IN718 SG-SRAN model from the
# unified C1 runs. See analysis/reviewer_unified/README.md for what each step feeds.
#
#   GPU=3 analysis/reviewer_unified/run_all.sh <step>     # one step
#   GPU=3 analysis/reviewer_unified/run_all.sh check      # readiness of every input (no GPU)
#   GPU=3 analysis/reviewer_unified/run_all.sh all        # every step in order (stops at first failure)
#   FORCE=1 ...                                           # redo inference even if summary.json exists
#
# Each step writes to analysis/out/reviewer_unified_C1/<step>/ (symlink to /data3) and a
# log <step>/run_<timestamp>.log. Inference outputs go to the run's own exp dir
# (inference/test_best or inference/train_best), which for every C1 run is on /data3.
# A step exits with code 3 and writes nothing if its inputs are missing / training unfinished.
set -euo pipefail

ROOT=/data/home/umang/Materials/Reynolds-QSR_paper
PY=/data/home/umang/miniconda3/envs/material/bin/python
export PATH="$(dirname "$PY"):$PATH"     # jupyter kernel "python3" -> material env
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib_ru NUMBA_CACHE_DIR=/tmp/numba_ru
GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU
OUT=$ROOT/analysis/out/reviewer_unified_C1
RU=$ROOT/analysis/reviewer_unified
C1B=experiments/reviewer_cluster_threshold/IN718
UNI=experiments/reviewer_unified_C1/IN718
CONI=experiments/Zero_shot_performance_CoNi_x250/unified_C1_s42
PANEL=analysis/out/reviewer_in718_w5c5_full_panel
SEEDS="42 43 44 45 46"
cd "$ROOT"

die() { echo "[run_all] $*" >&2; exit 3; }
need() { for p in "$@"; do [ -e "$p" ] || die "missing input: $p"; done; }
finished() { [ -f "$1/train.out" ] && tail -c 4000 "$1/train.out" | grep -q "Best val loss"; }
need_finished() { for r in "$@"; do finished "$r" || die "training not finished: $r"; done; }
on_data3() { local r; r=$(readlink -f "$1"); [[ "$r" == /data3/* ]] || die "$1 resolves to $r (not /data3); refusing to write"; }
space() { local a; a=$(df --output=avail -BG /data3 | tail -1 | tr -dc 0-9); [ "$a" -gt 20 ] || die "/data3 has only ${a}G free"; }
c1() { echo "$C1B/sgsran_w5_cluster5deg_ti64conv_s$1"; }

# infer <exp_dir> <Split> <out_subdir>: inference with the run's own best_model.pt (absolute path).
infer() {
  local exp=$1 split=$2 sub=$3
  need "$exp/config_new.json" "$exp/checkpoints/best_model.pt"
  on_data3 "$exp"
  if [ -f "$exp/inference/$sub/summary.json" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "skip inference (exists): $exp/inference/$sub"; return 0; fi
  if pgrep -f "infer_iso_embedding_sr_attn.*--exp_dir $exp " >/dev/null; then die "inference already running for $exp"; fi
  echo "[$(date +%T)] infer $exp $split -> inference/$sub (GPU $GPU)"
  $PY -m inference.infer_iso_embedding_sr_attn --exp_dir "$exp" --config config_new.json \
      --checkpoint "$ROOT/$exp/checkpoints/best_model.pt" --split "$split" \
      --out_dir "$exp/inference/$sub" --skip_ipf
}

# ---------------------------------------------------------------- steps
step_check() {
  local ok=0 miss=0
  chk() { if [ -e "$1" ]; then printf '  ok       %s\n' "$1"; ok=$((ok+1)); else printf '  MISSING  %s\n' "$1"; miss=$((miss+1)); fi; }
  chkf() { if finished "$1"; then printf '  done     %s\n' "$1"; ok=$((ok+1)); else printf '  RUNNING  %s\n' "$1"; miss=$((miss+1)); fi; }
  echo "C1 main runs (training / test inference / panel JSON):"
  for s in $SEEDS; do chkf "$(c1 $s)"; chk "$(c1 $s)/inference/test_best/summary.json"; chk "$PANEL/sgsran_w5_cluster5deg_ti64conv_s$s.json"; done
  echo "C1 sweep-score JSONs (robustness):"
  chk analysis/out/reviewer_cluster_threshold_sweep/IN718_cluster5deg_ti64conv_s42.json
  for s in 43 44 45 46; do chk analysis/out/reviewer_cluster_threshold_sweep/IN718_cluster5deg_ti64conv_s$s.json; done
  echo "Unified-C1 auxiliary runs:"
  for r in scaling_x2_s42 scaling_x8_s42 allepochs_s42 train50pct_s42 train25pct_s42 train10pct_eqsteps_s42 train5pct_eqsteps_s42 train2pct_s42 train1pct_s42; do chkf "$UNI/$r"; done
  for m in bicubic nearest; do for s in $SEEDS; do chkf "$UNI/no_routing_${m}_s$s"; done; done
  for r in scaling_x2_s42 scaling_x8_s42; do chk "$UNI/$r/inference/test_best/summary.json"; done
  echo "CoNi:"; chk "$CONI/config_new.json"; chk "$CONI/checkpoints/best_model.pt"; chk "$CONI/inference/train_best/summary.json"
  echo "ok=$ok missing/running=$miss"
}

# Fallback only: the separate job normally writes these. Infers + evaluates any C1 seed
# whose training finished but whose test inference / panel JSON is missing.
step_c1_panel_missing() {
  space
  for s in $SEEDS; do
    local e; e=$(c1 $s)
    finished "$e" || { echo "s$s training not finished; skipped"; continue; }
    if pgrep -f "(infer_iso_embedding_sr_attn|evaluate_single_sgsran_summary).*sgsran_w5_cluster5deg_ti64conv_s$s[/ ]" >/dev/null; then
      echo "s$s: another inference/eval process is running; skipped"; continue; fi
    infer "$e" Test test_best
    local j=$PANEL/sgsran_w5_cluster5deg_ti64conv_s$s.json
    if [ ! -f "$j" ]; then
      $PY analysis/evaluate_single_sgsran_summary.py --symmetry O --device cuda:0 --composition-device cuda:0 \
        --summary "$e/inference/test_best/summary.json" --label "sgsran_w5_cluster5deg_ti64conv_s$s" \
        --task 'IN718 unified C1' --out-json "$j" --out-csv "${j%.json}.csv"
    fi
  done
}

step_u3_1() { $PY $RU/u3_1_aggregate_c1_panel.py; }

step_u3_2() { need_finished "$(c1 42)"; need "$(c1 42)/inference/test_best/summary.json"
  $PY $RU/composition_wrapper.py --dataset IN718_indist --gpus 0; }

step_u3_3() { $PY $RU/u3_3_boundary_pr_c1.py; }

step_u3_4_coni_infer() {
  need_finished "$(c1 42)"; space
  $PY $RU/make_coni_config.py config
  $PY $RU/make_coni_config.py checkpoint
  on_data3 "$CONI"
  infer "$CONI" Train train_best
  $PY - <<EOF
import json; d=json.load(open("$CONI/inference/train_best/summary.json"))
assert d["num_samples"] == 20 and d["split"] == "Train", (d["num_samples"], d["split"])
print("CoNi inference OK:", d["num_samples"], "patches; checkpoint", d["checkpoint"])
EOF
}

step_u3_4_coni_metrics() {
  need "$CONI/inference/train_best/summary.json"
  $PY $RU/u3_4_coni_metrics.py zeroshot
  $PY $RU/u3_4_coni_metrics.py p68 --device cuda:0
  $PY $RU/composition_wrapper.py --dataset CoNi_zeroshot --gpus 0
}

step_u3_5_decoder() {
  $PY $RU/u3_5_decoder_diagnostics.py identity
  $PY $RU/u3_5_decoder_diagnostics.py fullmap
  $PY $RU/u3_5_decoder_diagnostics.py resolution
  $PY $RU/u3_5_decoder_diagnostics.py warmstart
  $PY $RU/u3_5_decoder_diagnostics.py batchsize
  $PY $RU/u3_5_decoder_diagnostics.py summary
}

step_u3_6_noise() { $PY $RU/u3_6_input_noise_c1.py; }

step_u3_7_trainsize() { $PY $RU/u3_7_trainsize_c1.py; }

step_u3_8_no_routing() {
  local d=$OUT/u3_8_no_routing; mkdir -p "$d"; space
  for m in bicubic nearest; do for s in $SEEDS; do need_finished "$UNI/no_routing_${m}_s$s"; done; done
  for m in bicubic nearest; do for s in $SEEDS; do
    local e=$UNI/no_routing_${m}_s$s
    infer "$e" Test test_best
    [ -f "$d/IN718_${m}_s$s.json" ] || $PY analysis/evaluate_single_sgsran_summary.py \
      --summary "$e/inference/test_best/summary.json" --label "SG-SRAN no-routing $m (C1)" \
      --task "IN718 4x4 no-routing $m (unified C1)" --symmetry O --device cuda:0 --composition-device cuda:0 \
      --chunk-centers 8192 --out-json "$d/IN718_${m}_s$s.json" --out-csv "$d/IN718_${m}_s$s.csv"
  done; done
  # routed C1 model rows in the same table (copied, not recomputed); mode key "routedC1"
  for s in $SEEDS; do need "$PANEL/sgsran_w5_cluster5deg_ti64conv_s$s.json"; cp "$PANEL/sgsran_w5_cluster5deg_ti64conv_s$s.json" "$d/IN718_routedC1_s$s.json"; done
  $PY analysis/aggregate_no_routing_seed_ablation.py --input-dir "$d"
  echo "Published (architecture-MISMATCHED, code-default) controls for a labelled footnote only:"
  echo "  analysis/out/no_routing_seed_ablation_20260723/aggregate_metrics.csv"
}

step_u3_9_stagewise() { $PY $RU/u3_9_stagewise_c1.py numbers; }

step_u3_10_sensitivity() { $PY $RU/u3_10_sensitivity_table.py; }

step_u4_1_fig4a() { $PY $RU/u4_1_fig4a_patch_comparison.py patch; $PY $RU/u4_1_fig4a_patch_comparison.py render; }

step_u4_2_ed_fig3a() { $PY $RU/u4_2_ed_fig3a_model_figure.py; }

step_u4_3_scaling() {
  space
  for r in scaling_x2_s42 scaling_x8_s42; do need_finished "$UNI/$r"; done
  infer "$UNI/scaling_x2_s42" Test test_best
  infer "$UNI/scaling_x8_s42" Test test_best
  $PY $RU/u4_3_scaling_c1.py
}

step_u4_4_walkthrough() {
  need_finished "$(c1 42)"
  $PY $RU/u4_4_walkthrough.py make
  mkdir -p "$OUT/u4_4_ed_fig5_walkthrough/panels"
  (cd "$RU" && jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
     --ExecutePreprocessor.kernel_name=python3 IN718_C1_s42_visual_walkthrough.ipynb \
     --output-dir "$OUT/u4_4_ed_fig5_walkthrough" --output IN718_C1_s42_visual_walkthrough.executed.ipynb)
  $PY $RU/u4_4_walkthrough.py render
}

step_u4_5_fig6() { $PY $RU/u3_9_stagewise_c1.py figure --panel-b-ckpt "${PANEL_B_CKPT:-allepochs_best}"; }

step_u4_7_coni_fig() { $PY $RU/u4_7_coni_figure.py; }

step_param_counts() { CUDA_VISIBLE_DEVICES= $PY $RU/param_counts.py; }

step_config_diff() {
  mkdir -p "$OUT/config_diff"
  $PY $RU/config_diff.py c1_vs_ti64 | tee "$OUT/config_diff/c1_vs_ti64.md"
  $PY $RU/config_diff.py coni | tee "$OUT/config_diff/coni_old_vs_new.md"
}

ORDER="param_counts config_diff c1_panel_missing u3_1 u3_2 u3_3 u3_4_coni_infer u3_4_coni_metrics u3_5_decoder \
u3_6_noise u3_7_trainsize u3_8_no_routing u3_9_stagewise u3_10_sensitivity u4_1_fig4a u4_2_ed_fig3a u4_3_scaling \
u4_4_walkthrough u4_5_fig6 u4_7_coni_fig"

run_step() {
  local s=$1
  declare -F "step_$s" >/dev/null || die "unknown step '$s'. Steps: check all $ORDER"
  mkdir -p "$OUT/$s"
  local log; log="$OUT/$s/run_$(date +%Y%m%d_%H%M%S).log"
  echo "== step $s (GPU=$GPU) log: $log"
  ( "step_$s" ) 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

case "${1:-}" in
  ""|-h|--help) sed -n 2,14p "$0"; echo "Steps: check all $ORDER";;
  check) step_check;;
  all) for s in $ORDER; do run_step "$s"; done;;
  *) for s in "$@"; do run_step "$s"; done;;
esac
