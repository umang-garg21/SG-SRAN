#!/usr/bin/env bash
set -euo pipefail

SOURCE_IMAGE="${SOURCE_IMAGE:-ebsdsr:sgsran-volume-v0.0.3}"
TARGET_IMAGE="${1:-nail04.ece.ucsb.edu:5000/ebsdsr:v0.0.3-sgsran-volume}"

case "$TARGET_IMAGE" in
  *:v0.0.1|*:v0.0.2|*:latest)
    echo "Refusing protected tag: $TARGET_IMAGE" >&2
    echo "Use the v0.0.3-sgsran-volume staging candidate." >&2
    exit 1
    ;;
esac

docker image inspect "$SOURCE_IMAGE" >/dev/null
docker tag "$SOURCE_IMAGE" "$TARGET_IMAGE"
docker push "$TARGET_IMAGE"
echo "Published $TARGET_IMAGE"

