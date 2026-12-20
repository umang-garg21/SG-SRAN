#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-ebsdsr:sgsran-paper}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HANDOFF_DIR/smoke-output}"
CACHE_DIR="${CACHE_DIR:-$HANDOFF_DIR/smoke-cache}"
CHECKPOINT_DIR="$HANDOFF_DIR/checkpoints"
HCP_INPUT="$HANDOFF_DIR/fixtures/hcp_bisque_exact/input/Ti64_LR.npy"
FCC_INPUT="$HANDOFF_DIR/fixtures/fcc_in718/IN718_LR.npy"

docker image inspect "$IMAGE" >/dev/null

GPU_ARGS=()
DEVICE="cuda"
if docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" >/dev/null 2>&1; then
  GPU_ARGS=(--gpus all)
elif [[ "${ALLOW_CPU:-0}" == "1" ]]; then
  DEVICE="cpu"
  echo "WARNING: NVIDIA Docker runtime unavailable; running the slow CPU test." >&2
else
  echo "NVIDIA Docker runtime is unavailable." >&2
  echo "Fix GPU access or explicitly use ALLOW_CPU=1 for a slow CPU test." >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT/hcp" "$OUTPUT_ROOT/fcc" "$CACHE_DIR"

docker run --rm "${GPU_ARGS[@]}" \
  -e SGSRAN_DEVICE="$DEVICE" \
  -e SGSRAN_HCP_CHECKPOINT=/checkpoints/hcp_best_model.pt \
  -v "$CHECKPOINT_DIR:/checkpoints:ro" \
  -v "$HCP_INPUT:/fixtures/Ti64_LR.npy:ro" \
  -v "$OUTPUT_ROOT/hcp:/outputs" \
  -v "$CACHE_DIR:/cache" \
  "$IMAGE" python3 -m bisque.run_module \
    --input /fixtures/Ti64_LR.npy \
    --material HCP \
    --output-dir /outputs

docker run --rm "${GPU_ARGS[@]}" \
  -e SGSRAN_DEVICE="$DEVICE" \
  -e SGSRAN_FCC_CHECKPOINT=/checkpoints/fcc_epoch_0012.pt \
  -v "$CHECKPOINT_DIR:/checkpoints:ro" \
  -v "$FCC_INPUT:/fixtures/IN718_LR.npy:ro" \
  -v "$OUTPUT_ROOT/fcc:/outputs" \
  -v "$CACHE_DIR:/cache" \
  "$IMAGE" python3 -m bisque.run_module \
    --input /fixtures/IN718_LR.npy \
    --material FCC \
    --output-dir /outputs

docker run --rm \
  -v "$HANDOFF_DIR/scripts:/validation:ro" \
  -v "$OUTPUT_ROOT:/outputs:ro" \
  "$IMAGE" python3 /validation/validate_smoke_outputs.py /outputs

echo "FCC and HCP smoke tests passed. Outputs: $OUTPUT_ROOT"

