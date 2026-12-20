#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="$HANDOFF_DIR/docker-image/ebsdsr_sgsran-paper.tar.gz"
IMAGE="ebsdsr:sgsran-paper"
EXPECTED_ID="sha256:e3514e1769d13336045fab82ff4d19a55ac764d442d1129a2773938f086625a5"

if [[ ! -s "$ARCHIVE" ]]; then
  echo "Missing image archive: $ARCHIVE" >&2
  echo "Use scripts/build_image.sh to build from the included source." >&2
  exit 1
fi

gzip -dc "$ARCHIVE" | docker load
ACTUAL_ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"

if [[ "$ACTUAL_ID" != "$EXPECTED_ID" ]]; then
  echo "Loaded image ID mismatch: expected $EXPECTED_ID, got $ACTUAL_ID" >&2
  exit 1
fi

echo "Loaded and verified $IMAGE ($ACTUAL_ID)."

