#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-ebsdsr:sgsran-volume-v0.0.3}"
BUILD_NETWORK="${DOCKER_BUILD_NETWORK:-default}"

docker build \
  --network "$BUILD_NETWORK" \
  --file "$HANDOFF_DIR/source/Dockerfile.bisque" \
  --tag "$IMAGE" \
  "$HANDOFF_DIR/source"

docker image inspect "$IMAGE" --format 'Built {{.Id}} ({{.Size}} bytes)'

