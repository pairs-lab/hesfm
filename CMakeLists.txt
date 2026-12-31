cmake_minimum_required(VERSION 3.0.2)
project(hesfm)

set(HESFM_VERSION "1.0.0")
add_definitions(-DHESFM_VERSION_STRING="${HESFM_VERSION}")

#==============================================================================
# Compiler Settings
#==============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

#==============================================================================
# Find Dependencies
#==============================================================================

# Catkin packages
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  cv_bridge
  image_transport
  tf2
  tf2_ros
  tf2_eigen
  tf2_geometry_msgs
  pcl_ros
  message_filters
  pcl_conversions
  message_generation
  nodelet
)

  
# System packages
find_package(Eigen3 REQUIRED)
find_package(PCL 1.10 REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Boost REQUIRED COMPONENTS system filesystem)

# Optional: CUDA for GPU acceleration
find_package(CUDA QUIET)
if(CUDA_FOUND)
  message(STATUS "CUDA found: ${CUDA_VERSION}")
  add_definitions(-DUSE_CUDA)
endif()

## OpenMP for parallel processing
find_package(OpenMP)
if(OPENMP_FOUND)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

#==============================================================================
# Messages, Services, Actions
#==============================================================================

# Custom messages
add_message_files(
  FILES
  ExplorationGoal.msg
  ExplorationGoalArray.msg
  GaussianPrimitive.msg
  GaussianPrimitiveArray.msg
  SemanticMap.msg
  SemanticMapCell.msg
  SemanticPoint.msg
  SemanticPointCloud.msg
  UncertaintyInfo.msg
  HelixUtilityTerms.msg
  HelixGoal.msg
  HelixGoalArray.msg
  ObjectLandmark.msg
  ObjectLandmarkArray.msg
)

# Custom services
add_service_files(
  FILES
  GetExplorationGoals.srv
  GetMapInfo.srv
  GetSemanticMap.srv
  QueryPoint.srv
  QueryRegion.srv
  ResetMap.srv
  SaveMap.srv
  SetParameters.srv
)

# Generate messages
generate_messages(
  DEPENDENCIES
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
)

#==============================================================================
# Catkin Package
#==============================================================================

catkin_package(
  INCLUDE_DIRS 
    include
  LIBRARIES 
    hesfm_core
  CATKIN_DEPENDS 
    roscpp 
    rospy 
    std_msgs 
    sensor_msgs 
    geometry_msgs 
    nav_msgs
    visualization_msgs 
    cv_bridge 
    image_transport 
    tf2 
    tf2_ros
    tf2_eigen
    tf2_geometry_msgs 
    pcl_ros 
    message_filters
    pcl_conversions 
    message_runtime
    nodelet
  DEPENDS 
    EIGEN3 
    PCL 
    OpenCV
    Boost
)

#==============================================================================
# Include Directories
#==============================================================================

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
)

link_directories(
  ${PCL_LIBRARY_DIRS}
)

add_definitions(
  ${PCL_DEFINITIONS}
)

## ==========================================================================
## HESFM Core Library
## ==========================================================================

add_library(hesfm_core
  src/hesfm_core/uncertainty.cpp
  src/hesfm_core/gaussian_primitives.cpp
  src/hesfm_core/adaptive_kernel.cpp
  src/hesfm_core/functional.cpp
  src/hesfm_core/corridor.cpp
  src/hesfm_core/semantic_map.cpp
  src/hesfm_core/self_calibration.cpp
  src/hesfm_core/config.cpp
  src/hesfm_core/exploration.cpp
  src/hesfm_core/helix_utility.cpp
  src/hesfm_core/helix_occupancy.cpp
  src/hesfm_core/helix_planner.cpp
)

add_dependencies(hesfm_core
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
  yaml-cpp
)

## HELIX sparse object landmark layer (helix_objects.h; ROS-free, Eigen only)
target_sources(hesfm_core PRIVATE
  src/hesfm_core/helix_objects.cpp
)

## HELIX localisation back end (pose graph, surfel registration) and the
## planner for usable map (ROS-free, Eigen only)
target_sources(hesfm_core PRIVATE
  src/hesfm_core/helix_pose_graph.cpp
  src/hesfm_core/helix_registration.cpp
  src/hesfm_core/helix_localizer.cpp
  src/hesfm_core/helix_usable_map.cpp
  src/hesfm_core/helix_loop_forecast.cpp
  src/hesfm_core/helix_usable_planner.cpp
)

## HELIX object layer node (labelled cloud -> hesfm/ObjectLandmarkArray)
add_executable(helix_object_layer_node
  src/nodes/helix_object_layer_node.cpp
)

add_dependencies(helix_object_layer_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(helix_object_layer_node
  hesfm_core
  ${catkin_LIBRARIES}
)

install(TARGETS helix_object_layer_node
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## Costmap Node (2D)
add_executable(costmap_node
  src/nodes/costmap_node.cpp
)
 
add_dependencies(costmap_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
 
target_link_libraries(costmap_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)
 
## ==========================================================================
## 3D Semantic Costmap Node 
## ==========================================================================
 
add_executable(semantic_costmap_3d_node
  src/nodes/semantic_costmap_3d_node.cpp
)
 
add_dependencies(semantic_costmap_3d_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
 
target_link_libraries(semantic_costmap_3d_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)

## ==========================================================================
## ROS Nodes
## ==========================================================================

## HESFM Mapper Node
add_executable(hesfm_mapper_node
  src/nodes/hesfm_mapper_node.cpp
)

add_dependencies(hesfm_mapper_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(hesfm_mapper_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

## ==========================================================================
## Exploration Node (optional-not done)
## ==========================================================================
 
add_executable(exploration_node
  src/nodes/exploration_node.cpp
)
 
add_dependencies(exploration_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
 
target_link_libraries(exploration_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)

## ==========================================================================
## HELIX Planner Node
## ==========================================================================

add_executable(helix_planner_node
  src/nodes/helix_planner_node.cpp
)

add_dependencies(helix_planner_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(helix_planner_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)


## Semantic Cloud Node
add_executable(semantic_cloud_node
  src/nodes/semantic_cloud_node.cpp
)

add_dependencies(semantic_cloud_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(semantic_cloud_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

## LiDAR Semantic Cloud Node (with the self-calibration of the camera)
add_executable(lidar_semantic_cloud_node
  src/nodes/lidar_semantic_cloud_node.cpp
)

add_dependencies(lidar_semantic_cloud_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(lidar_semantic_cloud_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

## Visualization Node
add_executable(visualization_node
  src/nodes/visualization_node.cpp
)

add_dependencies(visualization_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(visualization_node
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)


## ==========================================================================
## Offline Benchmark Runner (drives HESFMPipeline on precomputed .hbf frames;
## no ROS master required — hesfm_core only uses the ROS_* log macros)
## ==========================================================================

add_executable(hesfm_benchmark
  src/tools/hesfm_benchmark.cpp
)

add_dependencies(hesfm_benchmark
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(hesfm_benchmark
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)

## Camera to LiDAR calibration of a recorded sequence, same as hesfm_benchmark
add_executable(hesfm_calibrate
  src/tools/hesfm_calibrate.cpp
)

target_link_libraries(hesfm_calibrate
  hesfm_core
)

## ==========================================================================
## HELIX teleport simulator (offline exploration benchmark on ScanNet meshes;
## no ROS master required, same as hesfm_benchmark)
## ==========================================================================

add_library(hesfm_helix_sim STATIC
  src/tools/helix_sim/json_min.cpp
  src/tools/helix_sim/scene.cpp
  src/tools/helix_sim/bvh.cpp
  src/tools/helix_sim/camera.cpp
  src/tools/helix_sim/navgrid.cpp
  src/tools/helix_sim/prepare.cpp
  src/tools/helix_sim/semantic_model.cpp
  src/tools/helix_sim/bank.cpp
  src/tools/helix_sim/noise_pool.cpp
  src/tools/helix_sim/metrics.cpp
  src/tools/helix_sim/mapper_adapter.cpp
  src/tools/helix_sim/sim_config.cpp
  src/tools/helix_sim/episode.cpp
  src/tools/helix_sim/replay.cpp
  src/tools/helix_sim/flight_link.cpp
  src/tools/helix_sim/executor.cpp
  src/tools/helix_sim/policies.cpp
  src/tools/helix_sim/layers.cpp
  src/tools/helix_sim/localization.cpp
  src/tools/helix_sim/estimated_map.cpp
  src/tools/helix_sim/helix_policy.cpp
  src/tools/helix_sim/baselines.cpp
  src/tools/helix_sim/ssmi_policy.cpp
  src/tools/helix_sim/nbvp/nbvp_planner.cpp
  src/tools/helix_sim/nbvp_map.cpp
  src/tools/helix_sim/nbvp_policy.cpp
)

target_include_directories(hesfm_helix_sim PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/tools
)

# The NBVP map adapter transcribes octomap's float ray walk: no fused
# multiply-adds, so its arithmetic is that of the source.
set_source_files_properties(src/tools/helix_sim/nbvp_map.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_dependencies(hesfm_helix_sim
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(hesfm_helix_sim
  hesfm_core
  ${catkin_LIBRARIES}
)

# The command line as a library function (helix_sim::benchmarkMain in
# src/tools/helix_sim/benchmark_main.h). The stock binary below is a one-line
# main() around it; a binary that registers more policies links the same
# library (the separate package helix_fuel builds helix_sim_benchmark_fuel
# this way, in the same catkin_make workspace).
add_library(hesfm_helix_sim_benchmark STATIC
  src/tools/helix_sim_benchmark.cpp
)

target_link_libraries(hesfm_helix_sim_benchmark
  hesfm_helix_sim
  hesfm_core
  ${catkin_LIBRARIES}
)

add_executable(helix_sim_benchmark
  src/tools/helix_sim_benchmark_main.cpp
)

target_link_libraries(helix_sim_benchmark
  hesfm_helix_sim_benchmark
  hesfm_helix_sim
  hesfm_core
  ${catkin_LIBRARIES}
)

install(TARGETS helix_sim_benchmark
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## Localisation of recorded episodes (drift draws, back end, usable coverage)
add_executable(helix_loc_replay
  src/tools/helix_loc_replay.cpp
)

target_link_libraries(helix_loc_replay
  hesfm_helix_sim
  hesfm_core
  ${catkin_LIBRARIES}
)

## ==========================================================================
## Nodelets
## ==========================================================================

add_library(hesfm_nodelets
  src/nodelets/hesfm_mapper_nodelet.cpp
  src/nodelets/semantic_cloud_nodelet.cpp
)

add_dependencies(hesfm_nodelets
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(hesfm_nodelets
  hesfm_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

## ==========================================================================
## Install
## ==========================================================================

## Install libraries
install(TARGETS hesfm_core hesfm_nodelets
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_GLOBAL_BIN_DESTINATION}
)

## Install executables
install(TARGETS 
  costmap_node
  semantic_costmap_3d_node
  exploration_node
  helix_planner_node
  hesfm_mapper_node
  semantic_cloud_node
  lidar_semantic_cloud_node
  visualization_node
  hesfm_benchmark
  hesfm_calibrate
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## Install headers
install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
  FILES_MATCHING PATTERN "*.h"
)

## Install launch files
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
  FILES_MATCHING PATTERN "*.launch"
)

## Install config files
install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
  FILES_MATCHING PATTERN "*.yaml"
)

## Install rviz files
install(DIRECTORY rviz/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/rviz
  FILES_MATCHING PATTERN "*.rviz"
)

## Install helper shell scripts
install(PROGRAMS
  scripts/tmux_hesfm_pipeline.sh
  scripts/tmux_helix_pipeline.sh
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## Install Python scripts
catkin_install_python(PROGRAMS
  scripts/exploration_goal_relay.py
  scripts/semantic_segmentation_node.py
  scripts/fps_monitor.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## Install nodelet plugin description
install(FILES nodelet_plugins.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

## ==========================================================================
## Testing
## ==========================================================================

if(CATKIN_ENABLE_TESTING)
  find_package(rostest REQUIRED)
  find_package(GTest REQUIRED)
  
  ## C++ unit tests
  catkin_add_gtest(test_uncertainty test/test_uncertainty.cpp)
  target_link_libraries(test_uncertainty
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  catkin_add_gtest(test_primitives test/test_primitives.cpp)
  target_link_libraries(test_primitives
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  catkin_add_gtest(test_core test/test_core.cpp)
  target_link_libraries(test_core
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
    yaml-cpp
  )

  ## Functional layer + evidential costmap + doorway + FA gating
  catkin_add_gtest(test_functional test/test_functional.cpp)
  target_link_libraries(test_functional
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX seven-term viewpoint utility
  catkin_add_gtest(test_helix_utility test/test_helix_utility.cpp)
  target_link_libraries(test_helix_utility
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX free-space layer (ray-carved occupancy, exact voxel traversal)
  catkin_add_gtest(test_helix_occupancy test/test_helix_occupancy.cpp)
  target_link_libraries(test_helix_occupancy
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX four-priority goal selection (planner library)
  catkin_add_gtest(test_helix_planner test/test_helix_planner.cpp)
  target_link_libraries(test_helix_planner
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## Camera to LiDAR calibration from the disagreement of the map
  catkin_add_gtest(test_self_calibration test/test_self_calibration.cpp)
  target_link_libraries(test_self_calibration
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## Tractography-style affordance corridors
  catkin_add_gtest(test_corridor test/test_corridor.cpp)
  target_link_libraries(test_corridor
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## Map save/load: full-state round-trip, legacy format, double precision
  catkin_add_gtest(test_map_io test/test_map_io.cpp)
  target_link_libraries(test_map_io
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX sparse object landmark layer (detector, tracker, drift growth)
  catkin_add_gtest(test_helix_objects test/test_helix_objects.cpp)
  target_link_libraries(test_helix_objects
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  catkin_add_gtest(test_helix_localizer test/test_helix_localizer.cpp)
  target_link_libraries(test_helix_localizer
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  catkin_add_gtest(test_helix_usable test/test_helix_usable.cpp)
  target_link_libraries(test_helix_usable
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## End-to-end core pipeline (uncertainty → primitives → map → costmap → corridors)
  catkin_add_gtest(test_integration test/test_integration.cpp)
  target_link_libraries(test_integration
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX teleport simulator: scene loader, BVH, camera, depth noise
  catkin_add_gtest(test_helix_sim test/test_helix_sim.cpp)
  target_link_libraries(test_helix_sim
    hesfm_helix_sim
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )
  target_compile_definitions(test_helix_sim PRIVATE
    HELIX_SIM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )

  ## HELIX teleport simulator: SSMI baseline (semantic Shannon mutual information)
  catkin_add_gtest(test_helix_ssmi test/test_helix_ssmi.cpp)
  target_link_libraries(test_helix_ssmi
    hesfm_helix_sim
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## HELIX teleport simulator: multi-look evidence bank (bank format version 2)
  catkin_add_gtest(test_helix_bank2 test/test_helix_bank2.cpp)
  target_link_libraries(test_helix_bank2
    hesfm_helix_sim
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )

  ## The mapping nodes, the nodelets and the evidential launch file on a synthetic room
  add_rostest(test/mapping_nodes.test DEPENDENCIES hesfm_mapper_node semantic_cloud_node)
  add_rostest(test/mapping_nodes.test ARGS nodelets:=true DEPENDENCIES hesfm_nodelets)
  add_rostest(test/mapping_nodes.test ARGS evidential:=true DEPENDENCIES hesfm_mapper_node)
  add_rostest(test/lidar_cloud.test DEPENDENCIES lidar_semantic_cloud_node)
endif()

#==============================================================================
# Status Messages
#==============================================================================

message(STATUS "")
message(STATUS "HESFM Configuration:")
message(STATUS "  Build type:     ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard:   ${CMAKE_CXX_STANDARD}")
message(STATUS "  Eigen version:  ${EIGEN3_VERSION}")
message(STATUS "  PCL version:    ${PCL_VERSION}")
message(STATUS "  OpenCV version: ${OpenCV_VERSION}")
if(CUDA_FOUND)
  message(STATUS "  CUDA version:   ${CUDA_VERSION}")
else()
  message(STATUS "  CUDA:           Not found")
endif()
message(STATUS "")

#==============================================================================
# HELIX teleport simulator: mission-time protocol tests
#==============================================================================

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(test_helix_time test/test_helix_time.cpp)
  target_link_libraries(test_helix_time
    hesfm_helix_sim
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )
  target_compile_definitions(test_helix_time PRIVATE
    HELIX_SIM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )

  ## NBVP port (nbvp/, Apache-2.0): frustum, ray rules, box check, gain, loop
  ## (the test transcribes octomap's float ray walk too: no fused multiply-adds)
  set_source_files_properties(test/test_helix_nbvp.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  catkin_add_gtest(test_helix_nbvp test/test_helix_nbvp.cpp)
  target_link_libraries(test_helix_nbvp
    hesfm_helix_sim
    hesfm_core
    ${catkin_LIBRARIES}
    ${GTEST_LIBRARIES}
  )
  target_compile_definitions(test_helix_nbvp PRIVATE
    HELIX_SIM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
endif()
