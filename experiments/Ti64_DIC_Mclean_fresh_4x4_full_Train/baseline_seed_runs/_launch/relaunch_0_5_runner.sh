#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 GPU RUN_NAME [RUN_NAME ...]" >&2
  exit 2
fi

GPU="$1"
shift

ROOT="/data/home/umang/Materials/Reynolds-QSR_paper"
RUN_ROOT="${ROOT}/experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/baseline_seed_runs"
PY="${ROOT}/training/train_jangid_baseline.py"
INF="${ROOT}/inference/infer_jangid_baseline.py"

cd "${ROOT}"

for RUN_NAME in "$@"; do
  EXP_DIR="${RUN_ROOT}/${RUN_NAME}"
  LOG_DIR="${EXP_DIR}/logs"
  OUT_DIR="${EXP_DIR}/inference/test_best"
  mkdir -p "${LOG_DIR}"

  echo "[$(date)] === ${RUN_NAME} on GPU ${GPU} ==="

  if [[ -f "${OUT_DIR}/summary.json" ]]; then
    echo "[$(date)] ${RUN_NAME}: summary exists; skipping."
    continue
  fi

  if [[ ! -f "${LOG_DIR}/train.done" ]]; then
    if [[ -f "${EXP_DIR}/checkpoints/last_checkpoint.pt" ]]; then
      echo "[$(date)] ${RUN_NAME}: resuming from last checkpoint."
      CUDA_VISIBLE_DEVICES="${GPU}" MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
        /data/home/umang/miniconda3/envs/material/bin/python "${PY}" \
        --exp_dir "${EXP_DIR}" --config config.json --skip_viz --gpu "${GPU}" --resume \
        > "${LOG_DIR}/train_relaunch_gpu${GPU}.log" 2>&1
    else
      echo "[$(date)] ${RUN_NAME}: training fresh."
      CUDA_VISIBLE_DEVICES="${GPU}" MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
        /data/home/umang/miniconda3/envs/material/bin/python "${PY}" \
        --exp_dir "${EXP_DIR}" --config config.json --skip_viz --gpu "${GPU}" \
        > "${LOG_DIR}/train_relaunch_gpu${GPU}.log" 2>&1
    fi
    touch "${LOG_DIR}/train.done"
  else
    echo "[$(date)] ${RUN_NAME}: train.done exists; skipping training."
  fi

  echo "[$(date)] ${RUN_NAME}: inference."
  CUDA_VISIBLE_DEVICES="${GPU}" MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
    /data/home/umang/miniconda3/envs/material/bin/python "${INF}" \
    --exp_dir "${EXP_DIR}" --config config.json --checkpoint best_model.pt \
    --split Test --out_dir "${OUT_DIR}" --max_visualizations 0 --gpu "${GPU}" \
    > "${LOG_DIR}/infer_relaunch_gpu${GPU}.log" 2>&1
  touch "${LOG_DIR}/infer.done"
done

echo "[$(date)] worker done on GPU ${GPU}: $*"
