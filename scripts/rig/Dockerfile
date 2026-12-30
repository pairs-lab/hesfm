# Drivers of the LiDAR and the camera to record, LiDAR-inertial odometry to process a recording, and all that the mapper needs.
#   docker build -t hesfm_rig scripts/rig                    # PC
#   docker build -t hesfm_rig --target record scripts/rig    # Jetson (JetPack 5 or 6), without the odometry
FROM ros:noetic-ros-base AS record

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-noetic-velodyne ros-noetic-realsense2-camera \
      ros-noetic-compressed-image-transport ros-noetic-compressed-depth-image-transport \
      ros-noetic-pcl-ros ros-noetic-tf ros-noetic-tf2-geometry-msgs ros-noetic-eigen-conversions \
      build-essential git libeigen3-dev python3-dev python3-numpy python3-opencv python3-yaml \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /ws/src && echo 'source /opt/ros/noetic/setup.bash' >> /etc/bash.bashrc
WORKDIR /rig

FROM record
# FAST-LIO2 includes two messages of the Livox driver. The driver itself is not needed for a Velodyne.
RUN cd /ws/src \
 && git clone -q https://github.com/Livox-SDK/livox_ros_driver livox && git -C livox checkout -q 3d240d5 \
 && mkdir livox_ros_driver && mv livox/livox_ros_driver/msg livox_ros_driver/ && rm -r livox \
 && printf '%s\n' 'cmake_minimum_required(VERSION 3.0.2)' 'project(livox_ros_driver)' \
      'find_package(catkin REQUIRED COMPONENTS std_msgs message_generation)' \
      'add_message_files(FILES CustomPoint.msg CustomMsg.msg)' 'generate_messages(DEPENDENCIES std_msgs)' \
      'catkin_package(CATKIN_DEPENDS std_msgs message_runtime)' > livox_ros_driver/CMakeLists.txt \
 && printf '%s\n' '<package format="2"><name>livox_ros_driver</name><version>0.0.1</version><description>messages</description>' \
      '<maintainer email="none@example.com">none</maintainer><license>MIT</license><buildtool_depend>catkin</buildtool_depend>' \
      '<depend>std_msgs</depend><build_depend>message_generation</build_depend><exec_depend>message_runtime</exec_depend></package>' \
      > livox_ros_driver/package.xml \
 && git clone -q https://github.com/hku-mars/FAST_LIO && git -C FAST_LIO checkout -q 7cc4175 && git -C FAST_LIO submodule -q update --init \
 && sed -i 's/CMAKE_BUILD_TYPE "Debug"/CMAKE_BUILD_TYPE "Release"/' FAST_LIO/CMakeLists.txt \
 && . /opt/ros/noetic/setup.sh && cd /ws \
 && catkin_make -j2 livox_ros_driver_generate_messages_cpp fast_lio_generate_messages_cpp && catkin_make -j2

# every shell of the image knows the workspace
RUN sed -i 's#^source .*#source /ws/devel/setup.bash --#' /ros_entrypoint.sh && echo 'source /ws/devel/setup.bash' >> /etc/bash.bashrc
