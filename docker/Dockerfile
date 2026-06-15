# =============================================================================
# thanhnc19/hesfm  —  environment image for HESFM / HELIX
#
# Like xurobotics/slide-slam, this image ships ONLY the runtime environment
# (ROS Noetic + PyTorch + CTU-MRS UAV stack + build tools + ROS deps). Your
# source code is NOT baked in: mount the catkin workspace at run time and build
# it inside the container with `catkin build` (see docker/run_hesfm_docker.sh).
#
# Build:   ./docker/build_docker.sh
# Push:    ./docker/push_docker.sh
# Run:     ./docker/run_hesfm_docker.sh
# =============================================================================
FROM xurobotics/slide-slam:latest

LABEL org.opencontainers.image.title="HESFM" \
      org.opencontainers.image.description="Hierarchical Evidential Semantic-Functional Mapping environment (ROS Noetic + PyTorch CUDA + CTU-MRS)" \
      org.opencontainers.image.source="https://github.com/thanhnguyencanh/hesfm" \
      maintainer="Thanh Nguyen Canh <thanhnc@jaist.ac.jp>"

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=noetic \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

SHELL ["/bin/bash", "-c"]

# -----------------------------------------------------------------------------
# 1. Refresh the ROS apt key/repo (the base image's key can be expired)
# -----------------------------------------------------------------------------
RUN apt-get update --allow-unauthenticated -o Acquire::AllowInsecureRepositories=true && \
    apt-get install -y --no-install-recommends \
        wget curl ca-certificates gnupg2 lsb-release software-properties-common && \
    wget -qO /usr/share/keyrings/ros-archive-keyring.gpg \
        https://raw.githubusercontent.com/ros/rosdistro/master/ros.key && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1-latest.list && \
    apt-get update && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2. ROS build tooling + HESFM package dependencies
#    (covers every find_package COMPONENT in hesfm/CMakeLists.txt plus the
#     RealSense driver, move_base, PCL/Eigen/OpenCV/yaml-cpp, nodelets)
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git \
        python3-catkin-tools python3-rosdep python3-rosinstall python3-vcstools \
        libeigen3-dev libpcl-dev libyaml-cpp-dev libopencv-dev \
        ros-noetic-pcl-ros ros-noetic-pcl-conversions \
        ros-noetic-cv-bridge ros-noetic-image-transport \
        ros-noetic-tf2 ros-noetic-tf2-ros ros-noetic-tf2-eigen \
        ros-noetic-tf2-geometry-msgs ros-noetic-tf2-sensor-msgs \
        ros-noetic-message-filters ros-noetic-nodelet ros-noetic-pluginlib \
        ros-noetic-vision-msgs ros-noetic-grid-map \
        ros-noetic-move-base ros-noetic-map-server \
        ros-noetic-realsense2-camera ros-noetic-realsense2-description \
        ros-noetic-rviz ros-noetic-rqt-image-view \
        tmux tmuxinator && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 3. CTU-MRS UAV system (for the UAV stack used by HELIX) — optional but kept
#    to match the reference deployment. Toggle off with --build-arg MRS=0.
# -----------------------------------------------------------------------------
ARG MRS=1
RUN if [ "$MRS" = "1" ]; then \
        curl -sL https://ctu-mrs.github.io/ppa-stable/add_ros_ppa.sh | bash && \
        curl -sL https://ctu-mrs.github.io/ppa-stable/add_ppa.sh | bash && \
        apt-get update && \
        apt-get install -y --no-install-recommends ros-noetic-mrs-uav-system-full && \
        rm -rf /var/lib/apt/lists/* ; \
    fi

# -----------------------------------------------------------------------------
# 4. Python 3.12 + PyTorch (CUDA 12.8) for the F-EDL evidential segmentation.
#    cu128 wheels cover Ada (RTX 4090, sm_89) through Blackwell (sm_120).
#    This is the slowest layer (~15 min to build CPython); cache it well.
# -----------------------------------------------------------------------------
ARG PYTHON_VERSION=3.12.9
RUN apt-get update && apt-get install -y --no-install-recommends \
        zlib1g-dev libncurses5-dev libgdbm-dev libnss3-dev libssl-dev \
        libreadline-dev libffi-dev libsqlite3-dev libbz2-dev liblzma-dev uuid-dev && \
    wget -qO /tmp/python.tgz "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz" && \
    tar -xf /tmp/python.tgz -C /tmp && \
    cd "/tmp/Python-${PYTHON_VERSION}" && \
    ./configure --enable-optimizations --prefix=/usr/local && \
    make -j"$(nproc)" && make altinstall && \
    cd / && rm -rf /tmp/python.tgz "/tmp/Python-${PYTHON_VERSION}" && \
    /usr/local/bin/python3.12 -m pip install --upgrade pip && \
    rm -rf /var/lib/apt/lists/*

RUN /usr/local/bin/python3.12 -m pip install --no-cache-dir --pre \
        torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128 && \
    /usr/local/bin/python3.12 -m pip install --no-cache-dir \
        rospkg ultralytics numpy opencv-python pyyaml

# -----------------------------------------------------------------------------
# 5. Workspace mount point + convenience shell setup
#    The catkin workspace is mounted here at run time; sourcing devel/setup.bash
#    is a no-op until you have built it once inside the container.
# -----------------------------------------------------------------------------
ENV HESFM_WS=/opt/hesfm_ws
RUN mkdir -p ${HESFM_WS}/src && \
    grep -q "/opt/ros/noetic/setup.bash" /root/.bashrc || \
        echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc && \
    echo "[ -f ${HESFM_WS}/devel/setup.bash ] && source ${HESFM_WS}/devel/setup.bash" >> /root/.bashrc && \
    echo "export ROS_MASTER_URI=http://localhost:11311" >> /root/.bashrc

WORKDIR ${HESFM_WS}

# Verify the heavy bits resolved (fails the build early if torch/CUDA is broken)
RUN /usr/local/bin/python3.12 -c "import torch; print('torch', torch.__version__, 'arch', torch.cuda.get_arch_list())"

CMD ["bash"]
