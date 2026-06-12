#!/bin/bash
# =============================================================================
# tmux_helix_pipeline.sh — HESFM + HELIX active semantic SLAM in tmux
#
# Modeled on SLIDE_SLAM's tmux launchers
# (SLIDE_SLAM/backend/multi_robot_utils_launch/script/tmux_single_indoor_robot.sh):
# one tiled "Main" window with every node in its own pane, a "roscore" window,
# and a "Kill" window with the kill-session command pre-typed.
#
# Usage:
#   ./tmux_helix_pipeline.sh                 # live D455 camera
#   MODE=bag ./tmux_helix_pipeline.sh        # rosbag playback (sim time)
#
# Override any variable below via the environment, e.g.:
#   MODE=bag BAG_DIR=~/bags BAG_PATTERN='office_*.bag' ./tmux_helix_pipeline.sh
# =============================================================================

SESSION_NAME=${SESSION_NAME:-helix_nodes}

# --- run mode ---------------------------------------------------------------
MODE=${MODE:-live}                          # live | bag
BAG_PLAY_RATE=${BAG_PLAY_RATE:-0.5}
BAG_DIR=${BAG_DIR:-/opt/bags}
BAG_PATTERN=${BAG_PATTERN:-*.bag}
BAG_START=${BAG_START:-0}

# --- workspace / pipeline ----------------------------------------------------
WORKSPACE=${WORKSPACE:-$HOME/hesfm_ws}
CAMERA_NAME=${CAMERA_NAME:-camera}
SERIAL_NO=${SERIAL_NO:-}
SEGMENTATION_BACKEND=${SEGMENTATION_BACKEND:-esanet_trt}   # esanet_trt | dformer
ESANET_DATASET=${ESANET_DATASET:-sunrgbd}
USE_GOAL_RELAY=${USE_GOAL_RELAY:-false}
LAUNCH_RVIZ=${LAUNCH_RVIZ:-true}

CURRENT_DISPLAY=${DISPLAY}
if [ -z "${DISPLAY}" ]; then
  echo "DISPLAY is not set"
  CURRENT_DISPLAY=:0
fi

if [ -z "${TMUX}" ]; then
  TMUX= tmux new-session -s $SESSION_NAME -d
  echo "Starting new session."
else
  echo "Already in tmux, leave it first."
  exit
fi

SETUP_ROS_STRING="export ROS_MASTER_URI=http://localhost:11311; \
source /opt/ros/noetic/setup.bash; \
source $WORKSPACE/devel/setup.bash; \
export DISPLAY=$CURRENT_DISPLAY"

# Make mouse useful in copy mode
tmux setw -g mouse on

# ===========================================================================
# Window 1 — Main: one pane per pipeline stage (tiled)
#   1.0 sensor input    (D455 camera | rosbag play)
#   1.1 segmentation    (F-EDL evidential head)
#   1.2 HESFM + HELIX   (semantic cloud, mapper, costmap, planner)
#   1.3 RViz
#   1.4 monitor         (evidential map rate / top goal)
# ===========================================================================
tmux new-window -t $SESSION_NAME -n "Main"
tmux split-window -h -t $SESSION_NAME
tmux select-pane -t $SESSION_NAME:1.0
tmux split-window -v -t $SESSION_NAME
tmux select-pane -t $SESSION_NAME:1.2
tmux split-window -v -t $SESSION_NAME
tmux select-pane -t $SESSION_NAME:1.0
tmux split-window -h -t $SESSION_NAME

# 1.0 — sensor input
tmux select-pane -t $SESSION_NAME:1.0
if [ "$MODE" = "bag" ]; then
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 3; cd $BAG_DIR && rosbag play $BAG_PATTERN --clock -r $BAG_PLAY_RATE -s $BAG_START" Enter
else
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 3; roslaunch hesfm d455_camera.launch camera_name:=$CAMERA_NAME serial_no:=$SERIAL_NO" Enter
fi

# 1.1 — evidential segmentation (camera launched separately above)
tmux select-pane -t $SESSION_NAME:1.1
tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 5; roslaunch hesfm segmentation_only.launch launch_camera:=false camera_name:=$CAMERA_NAME backend:=$SEGMENTATION_BACKEND esanet_dataset:=$ESANET_DATASET visualize:=false rviz:=false publish_uncertainty:=true" Enter

# 1.2 — HESFM mapper + HELIX planner (camera + segmentation disabled here)
tmux select-pane -t $SESSION_NAME:1.2
tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 8; roslaunch hesfm helix.launch launch_camera:=false launch_segmentation:=false camera_name:=$CAMERA_NAME segmentation_backend:=$SEGMENTATION_BACKEND use_goal_relay:=$USE_GOAL_RELAY rviz:=false" Enter

# 1.3 — RViz
tmux select-pane -t $SESSION_NAME:1.3
if [ "$LAUNCH_RVIZ" = "true" ]; then
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 10; rviz -d $WORKSPACE/src/hesfm/rviz/hesfm_exploration.rviz" Enter
else
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; echo 'RViz disabled (LAUNCH_RVIZ=false). Pane ready.'" Enter
fi

# 1.4 — monitor: evidential map rate + current HELIX top goal
tmux select-pane -t $SESSION_NAME:1.4
tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 12; rostopic hz /evidential_map & rostopic echo /helix/top_goal" Enter

tmux select-layout -t $SESSION_NAME tiled

# ===========================================================================
# Window 2 — roscore (+ sim time when playing bags)
# ===========================================================================
tmux new-window -t $SESSION_NAME -n "roscore"
tmux split-window -h -t $SESSION_NAME
tmux select-pane -t $SESSION_NAME:2.0
tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; roscore" Enter
tmux select-pane -t $SESSION_NAME:2.1
if [ "$MODE" = "bag" ]; then
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 1; rosparam set /use_sim_time true" Enter
else
  tmux send-keys -t $SESSION_NAME "$SETUP_ROS_STRING; sleep 1; rosparam set /use_sim_time false" Enter
fi

# ===========================================================================
# Window 3 — Kill: command pre-typed, press Enter to tear everything down
# ===========================================================================
tmux new-window -t $SESSION_NAME -n "Kill"
tmux send-keys -t $SESSION_NAME "tmux kill-session -t ${SESSION_NAME}"

tmux select-window -t $SESSION_NAME:1
tmux -2 attach-session -t $SESSION_NAME
