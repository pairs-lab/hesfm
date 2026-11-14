/**
 * @file replay.cpp
 * @brief Human-trajectory replay for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/replay.h"

#include <Eigen/SVD>

#include <algorithm>

namespace helix_sim {

Eigen::Isometry3d sensorPoseFromCamera(const Eigen::Matrix4d& camera_to_world) {
    // Sensor axes written in the camera frame: boresight = +z_cam,
    // left = -x_cam, up = -y_cam.
    Eigen::Matrix3d sensor_in_camera;
    sensor_in_camera.col(0) = Eigen::Vector3d(0.0, 0.0, 1.0);
    sensor_in_camera.col(1) = Eigen::Vector3d(-1.0, 0.0, 0.0);
    sensor_in_camera.col(2) = Eigen::Vector3d(0.0, -1.0, 0.0);
    const Eigen::Matrix3d raw = camera_to_world.block<3, 3>(0, 0) * sensor_in_camera;
    // Nearest rotation (the file stores 9 significant digits).
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d rotation = svd.matrixU() * svd.matrixV().transpose();
    if (rotation.determinant() < 0.0) {
        Eigen::Matrix3d u = svd.matrixU();
        u.col(2) *= -1.0;
        rotation = u * svd.matrixV().transpose();
    }
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = rotation;
    pose.translation() = camera_to_world.block<3, 1>(0, 3);
    return pose;
}

ReplayPlan planReplay(const std::vector<RealPose>& poses, int stride, double budget_m,
                      int max_frames, double frame_rate_hz) {
    ReplayPlan plan;
    plan.poses_available = static_cast<int>(poses.size());
    stride = std::max(stride, 1);
    double length = 0.0;
    bool cut = false;
    Eigen::Vector3d previous = Eigen::Vector3d::Zero();
    int first_frame = 0;
    for (std::size_t i = 0; i < poses.size(); i += static_cast<std::size_t>(stride)) {
        const RealPose& p = poses[i];
        const Eigen::Vector3d centre = p.camera_to_world.block<3, 1>(0, 3);
        if (plan.poses_selected == 0) {
            first_frame = p.frame_index;
        } else {
            length += (centre - previous).norm();
        }
        previous = centre;
        ++plan.poses_selected;
        if (cut) {
            continue;  // still measuring the full path length
        }
        if (budget_m > 0.0 && length > budget_m) {
            plan.stop_reason = "budget_path";
            cut = true;
            continue;
        }
        if (max_frames > 0 && static_cast<int>(plan.frames.size()) >= max_frames) {
            plan.stop_reason = "max_frames";
            cut = true;
            continue;
        }
        ReplayFrame f;
        f.source_frame = p.frame_index;
        f.sensor_pose = sensorPoseFromCamera(p.camera_to_world);
        f.path_length = length;
        f.sim_time = (p.frame_index - first_frame) / frame_rate_hz;
        plan.frames.push_back(f);
    }
    plan.full_path_length = length;
    return plan;
}

}  // namespace helix_sim
