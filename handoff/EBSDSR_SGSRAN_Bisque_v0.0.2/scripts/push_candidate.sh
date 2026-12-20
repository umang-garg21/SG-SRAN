#!/usr/bin/env bash
set -euo pipefail

SOURCE_IMAGE="${SOURCE_IMAGE:-ebsdsr:sgsran-paper}"
TARGET_IMAGE="${1:-nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.2-sgsran}"

if [[ "$TARGET_IMAGE" == *":v0.0.1" && "${ALLOW_LEGACY_TAG_OVERWRITE:-0}" != "1" ]]; then
  echo "Refusing to overwrite the rollback tag v0.0.1." >&2
  echo "Use the candidate v0.0.2-sgsran tag for staging." >&2
  exit 1
fi

docker image inspect "$SOURCE_IMAGE" >/dev/null
docker tag "$SOURCE_IMAGE" "$TARGET_IMAGE"
docker push "$TARGET_IMAGE"

echo "Published $TARGET_IMAGE"

