#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-ebsdsr:sgsran-volume-v0.0.3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HANDOFF_DIR/smoke-output}"
NETWORK_MODE="${DOCKER_NETWORK_MODE:-host}"
CHECKPOINT_DIR="$HANDOFF_DIR/checkpoints"
CACHE_DIR="$HANDOFF_DIR/decoder-cache"

docker image inspect "$IMAGE" >/dev/null

GPU_ARGS=()
DEVICE="cuda:0"
GPU_DEVICE="${GPU_DEVICE:-all}"
if docker run --rm --network "$NETWORK_MODE" --gpus "$GPU_DEVICE" \
    --entrypoint nvidia-smi "$IMAGE" >/dev/null 2>&1; then
  GPU_ARGS=(--gpus "$GPU_DEVICE")
elif [[ "${ALLOW_CPU:-0}" == "1" ]]; then
  DEVICE="cpu"
  echo "WARNING: GPU runtime unavailable; CPU validation may be very slow." >&2
else
  echo "NVIDIA Docker runtime is unavailable." >&2
  echo "Fix GPU access or set ALLOW_CPU=1 for a slow CPU run." >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

run_case() {
  local name="$1"
  local material="$2"
  local input_mode="$3"
  local plane="$4"
  local input_file="$5"
  local checkpoint_env="$6"
  local checkpoint_path="$7"

  mkdir -p "$OUTPUT_ROOT/$name"
  docker run --rm --network "$NETWORK_MODE" "${GPU_ARGS[@]}" \
    -e SGSRAN_DEVICE="$DEVICE" \
    -e "$checkpoint_env=$checkpoint_path" \
    -v "$CHECKPOINT_DIR:/checkpoints:ro" \
    -v "$CACHE_DIR:/cache/decoder_lookup_tables" \
    -v "$input_file:/fixture/input.npy:ro" \
    -v "$OUTPUT_ROOT/$name:/outputs" \
    "$IMAGE" python3 -m bisque.run_module \
      --input /fixture/input.npy \
      --material "$material" \
      --input-mode "$input_mode" \
      --upsampling-plane "$plane" \
      --output-dir /outputs
}

run_case hcp_image HCP IMAGE XY \
  "$HANDOFF_DIR/fixtures/hcp_image/input/Ti64_LR.npy" \
  SGSRAN_HCP_CHECKPOINT /checkpoints/hcp_best_model.pt
run_case hcp_batch HCP BATCH XY \
  "$HANDOFF_DIR/fixtures/hcp_batch/input/hcp_batch_2x5x7.npy" \
  SGSRAN_HCP_CHECKPOINT /checkpoints/hcp_best_model.pt
run_case fcc_batch FCC BATCH XY \
  "$HANDOFF_DIR/fixtures/fcc_batch/input/fcc_batch_2x5x7.npy" \
  SGSRAN_FCC_CHECKPOINT /checkpoints/fcc_epoch_0012.pt
run_case hcp_volume_xy HCP VOLUME XY \
  "$HANDOFF_DIR/fixtures/hcp_volume/input/hcp_volume_3x4x2.npy" \
  SGSRAN_HCP_CHECKPOINT /checkpoints/hcp_best_model.pt
run_case hcp_volume_xz HCP VOLUME XZ \
  "$HANDOFF_DIR/fixtures/hcp_volume/input/hcp_volume_3x4x2.npy" \
  SGSRAN_HCP_CHECKPOINT /checkpoints/hcp_best_model.pt
run_case hcp_volume_yz HCP VOLUME YZ \
  "$HANDOFF_DIR/fixtures/hcp_volume/input/hcp_volume_3x4x2.npy" \
  SGSRAN_HCP_CHECKPOINT /checkpoints/hcp_best_model.pt

docker run --rm --network "$NETWORK_MODE" \
  -v "$HANDOFF_DIR/scripts:/validation:ro" \
  -v "$HANDOFF_DIR/fixtures:/fixtures:ro" \
  -v "$OUTPUT_ROOT:/outputs:ro" \
  "$IMAGE" python3 /validation/validate_smoke_outputs.py /outputs /fixtures

echo "All IMAGE, BATCH, and VOLUME smoke tests passed: $OUTPUT_ROOT"

