#!/usr/bin/env bash
set -euo pipefail

HANDOFF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HANDOFF_DIR"

if [[ ! -f CHECKSUMS.sha256 ]]; then
  echo "Missing $HANDOFF_DIR/CHECKSUMS.sha256" >&2
  exit 1
fi

sha256sum --check CHECKSUMS.sha256
echo "All handoff checksums passed."

