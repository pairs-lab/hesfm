# HESFM Docker

A ready-to-run **environment image** for HESFM / HELIX, published at
[`thanhnc19/hesfm`](https://hub.docker.com/r/thanhnc19/hesfm). Like
[`xurobotics/slide-slam`](https://hub.docker.com/r/xurobotics/slide-slam/tags),
the image carries only the runtime environment — ROS Noetic, PyTorch (CUDA
12.8), the CTU-MRS UAV stack, and all HESFM ROS dependencies. **Your source
code is not baked in:** you mount the catkin workspace at run time and build it
inside the container.

```
docker/
├── Dockerfile            # the environment recipe
├── build_docker.sh       # build (or retag) thanhnc19/hesfm
├── push_docker.sh        # docker login + push to Docker Hub
├── run_hesfm_docker.sh   # run a container with the workspace mounted
└── .dockerignore
```

## Publish the image (two ways)

### A. Fast — retag the image you already have working

You already have `activesemanticslam:latest`, which is exactly this
environment. Just retag and push it:

```bash
FROM_EXISTING=activesemanticslam:latest ./docker/build_docker.sh
./docker/push_docker.sh
```

### B. Reproducible — build from the Dockerfile

```bash
./docker/build_docker.sh        # ~30+ min (compiles CPython, pulls Torch nightly)
./docker/push_docker.sh
```

Useful overrides: `IMAGE=thanhnc19/hesfm TAG=v1.0 ./docker/build_docker.sh`,
`MRS=0 ./docker/build_docker.sh` (skip the CTU-MRS UAV stack).

`push_docker.sh` runs `docker login -u thanhnc19` if you are not already
authenticated, then pushes `:latest` (and any version tag). After it finishes
the image appears under <https://hub.docker.com/r/thanhnc19/hesfm/tags>.

## Run it

```bash
# edit the paths at the top of run_hesfm_docker.sh, or pass them as env vars:
HesfmWs=~/hesfm_ws BagsDir=~/hesfm_dataset ./docker/run_hesfm_docker.sh
```

Inside the container (first time only):

```bash
cd /opt/hesfm_ws
catkin build              # or: catkin_make
source devel/setup.bash
./src/hesfm/scripts/tmux_helix_pipeline.sh        # live D455
# MODE=bag BAG_DIR=/opt/bags BAG_PATTERN='office_*.bag' ./src/hesfm/scripts/tmux_helix_pipeline.sh
```

Re-running `run_hesfm_docker.sh` reattaches to the existing `hesfm_ros`
container instead of creating a new one.

## Notes

- GPU access uses `--gpus=all`; the run script auto-detects the NVIDIA runtime
  and falls back to CPU if it is absent.
- The CUDA 12.8 Torch wheels cover Ada (RTX 4090, `sm_89`) through Blackwell
  (`sm_120`); for a Jetson Orin build, swap the Torch section for the
  NVIDIA L4T PyTorch wheel.
- Pulling for the first time on another machine: `docker pull thanhnc19/hesfm:latest`.
