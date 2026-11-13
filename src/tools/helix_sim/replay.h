/**
 * @file replay.h
 * @brief Human-trajectory replay for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * The reference row of the benchmark: the simulated camera is placed at the
 * poses of the scan's real camera trajectory (the cached poses, every 10th
 * frame of the .sens file), with their real height, pitch and roll, and the
 * frames go through the same renderer, semantic model, mapper and metrics as
 * a planned episode.
 *
 * Path length = cumulative distance between consecutive replayed camera
 * centres. Simulated time = (frame index - first frame index) / sensor rate.
 */

#ifndef HESFM_HELIX_SIM_REPLAY_H
#define HESFM_HELIX_SIM_REPLAY_H

#include "helix_sim/prepare.h"

#include <Eigen/Geometry>

#include <string>
#include <vector>

namespace helix_sim {

/// Pose of the simulator's sensor frame (x boresight, y left, z up) for a
/// ScanNet camera_to_world matrix (camera frame: x right, y down, z forward).
/// The rotation is re-orthonormalised. Use it as the body pose of a
/// CameraModel whose mount pitch is 0.
Eigen::Isometry3d sensorPoseFromCamera(const Eigen::Matrix4d& camera_to_world);

struct ReplayFrame {
    int source_frame = 0;        ///< frame index in the .sens file
    Eigen::Isometry3d sensor_pose = Eigen::Isometry3d::Identity();
    double path_length = 0.0;    ///< cumulative [m]
    double sim_time = 0.0;       ///< [s]
};

struct ReplayPlan {
    std::vector<ReplayFrame> frames;
    int poses_available = 0;     ///< poses in the cache
    int poses_selected = 0;      ///< after the stride
    double full_path_length = 0.0;  ///< of all selected poses [m]
    /// "trajectory_end", "budget_path" or "max_frames".
    std::string stop_reason = "trajectory_end";
};

/// Select every `stride`-th cached pose and cut the list where the path
/// length would pass `budget_m` (<= 0: no cut) or after `max_frames`
/// (<= 0: no limit).
ReplayPlan planReplay(const std::vector<RealPose>& poses, int stride, double budget_m,
                      int max_frames, double frame_rate_hz);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_REPLAY_H
