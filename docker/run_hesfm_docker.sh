#!/usr/bin/env bash
# =============================================================================
# run_hesfm_docker.sh — start an interactive HESFM container.
#
# Mirrors SLIDE_SLAM's run_slide_slam_docker.sh: mounts your catkin workspace
# and bag directory into the thanhnc19/hesfm environment image, with GPU + X11
# so you can build (`catkin build`) and run RViz inside.
#
# Edit the three paths below (or pass them as env vars), then:
#   ./docker/run_hesfm_docker.sh
#
# Inside the container, first time only:
#   cd /opt/hesfm_ws && catkin build && source devel/setup.bash
#   ./src/hesfm/scripts/tmux_helix_pipeline.sh
# =============================================================================
set -euo pipefail

# --- point these at your machine ---------------------------------------------
HesfmWs="${HesfmWs:-$HOME/hesfm_ws}"                 # catkin workspace root
BagsDir="${BagsDir:-$HOME/hesfm_dataset}"           # rosbags / datasets
IMAGE="${IMAGE:-thanhnc19/hesfm:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-hesfm_ros}"

# --- X11 forwarding ----------------------------------------------------------
XAUTH="${XAUTHORITY:-$HOME/.Xauthority}"
xhost +local:root >/dev/null 2>&1 || true   # for the lazy and reckless

# --- reattach if the container already exists --------------------------------
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo ">> Container '${CONTAINER_NAME}' exists; starting & attaching."
  docker start "${CONTAINER_NAME}" >/dev/null
  exec docker exec -it "${CONTAINER_NAME}" bash
fi

# --- GPU flag: use --gpus all only if the nvidia runtime is present ----------
GPU_FLAG=""
if docker info 2>/dev/null | grep -qiE "nvidia|cdi"; then
  GPU_FLAG="--gpus=all"
else
  echo ">> NVIDIA container runtime not detected; running without GPU."
fi

mkdir -p "${BagsDir}"

exec docker run -it \
    --name="${CONTAINER_NAME}" \
    --net="host" \
    --privileged \
    ${GPU_FLAG} \
    --workdir="/opt/hesfm_ws" \
    --env="DISPLAY=${DISPLAY:-:0}" \
    --env="QT_X11_NO_MITSHM=1" \
    --env="XAUTHORITY=${XAUTH}" \
    --env="HESFM_WS=/opt/hesfm_ws" \
    --volume="${HesfmWs}:/opt/hesfm_ws" \
    --volume="${BagsDir}:/opt/bags" \
    --volume="${XAUTH}:${XAUTH}:rw" \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    "${IMAGE}" \
    bash
