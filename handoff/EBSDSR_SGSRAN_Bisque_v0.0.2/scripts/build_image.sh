#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

docker build \
  --file "$HANDOFF_DIR/source/Dockerfile.bisque" \
  --tag ebsdsr:sgsran-paper \
  "$HANDOFF_DIR/source"

docker image inspect ebsdsr:sgsran-paper \
  --format 'Built {{.Id}} ({{.Size}} bytes)'

