#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="$HANDOFF_DIR/docker-image/ebsdsr_sgsran-volume-v0.0.3.tar.gz"
IMAGE="ebsdsr:sgsran-volume-v0.0.3"
EXPECTED_ID="sha256:93f84af0768869f9e399ad209daea7cdff8013c9d290719d656383bf6f4de7e2"

if [[ ! -s "$ARCHIVE" ]]; then
  echo "Missing image archive: $ARCHIVE" >&2
  echo "Use scripts/build_image.sh to build from included source." >&2
  exit 1
fi

gzip -dc "$ARCHIVE" | docker load
ACTUAL_ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
if [[ "$ACTUAL_ID" != "$EXPECTED_ID" ]]; then
  echo "Loaded image ID mismatch: expected $EXPECTED_ID, got $ACTUAL_ID" >&2
  exit 1
fi

echo "Loaded and verified $IMAGE ($ACTUAL_ID)."

