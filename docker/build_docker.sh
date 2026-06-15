#!/usr/bin/env bash
# =============================================================================
# build_docker.sh — build (or retag) the thanhnc19/hesfm environment image.
#
# Two modes:
#   1) Build from the Dockerfile (reproducible, slow — pulls Torch nightly):
#        ./docker/build_docker.sh
#   2) Retag an already-working local image (fast, no rebuild):
#        FROM_EXISTING=activesemanticslam:latest ./docker/build_docker.sh
#
# Override the target name/tag with IMAGE / TAG:
#        IMAGE=thanhnc19/hesfm TAG=v1.0 ./docker/build_docker.sh
# =============================================================================
set -euo pipefail

IMAGE="${IMAGE:-thanhnc19/hesfm}"
TAG="${TAG:-latest}"
FROM_EXISTING="${FROM_EXISTING:-}"
MRS="${MRS:-1}"   # set MRS=0 to skip the CTU-MRS UAV stack

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "$FROM_EXISTING" ]]; then
  echo ">> Retagging existing image '$FROM_EXISTING' as '${IMAGE}:${TAG}'"
  if ! docker image inspect "$FROM_EXISTING" >/dev/null 2>&1; then
    echo "ERROR: local image '$FROM_EXISTING' not found." >&2
    exit 1
  fi
  docker tag "$FROM_EXISTING" "${IMAGE}:${TAG}"
else
  echo ">> Building '${IMAGE}:${TAG}' from docker/Dockerfile (MRS=${MRS})"
  docker build \
    --build-arg "MRS=${MRS}" \
    -t "${IMAGE}:${TAG}" \
    -f "${SCRIPT_DIR}/Dockerfile" \
    "${SCRIPT_DIR}"
fi

echo ">> Done. Image:"
docker image ls "${IMAGE}:${TAG}"
echo ">> Next: ./docker/push_docker.sh   (pushes ${IMAGE}:${TAG} to Docker Hub)"
