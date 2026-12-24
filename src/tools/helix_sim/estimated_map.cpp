/**
 * @file estimated_map.cpp
 * @brief The map a robot really has: built with the poses it estimates.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/estimated_map.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

namespace helix_sim {

using hesfm::HelixPlanarPose;

namespace {

Eigen::Matrix3d yawRotation(double yaw) {
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

hesfm::HelixOccupancyConfig freeSpaceConfig(double resolution) {
    hesfm::HelixOccupancyConfig config;
    config.resolution = resolution;
    return config;
}

/// More than rounding. Noise of 1e-16 must not decide a tie, such as the side
/// of a half turn: without drift the robot flies as on the true map.
bool moves(const HelixPlanarPose& t) {
    return std::hypot(t.x, t.y) > 1e-9 || std::fabs(hesfm::helixWrapAngle(t.yaw)) > 1e-9;
}

double msSince(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

EstimatedMap::EstimatedMap(const EstimatedMapConfig& config, const MapperSettings& mapper, const MapBounds& bounds,
                           const LayersConfig& layers, const LocalizationLayer& localization, Policy& policy)
    : config_(config),
      layers_(layers),
      localization_(localization),
      policy_(policy),
      mapper_(mapper, bounds),
      occupancy_(freeSpaceConfig(layers.free_space_resolution)),
      snapshot_(mapper.config.map.resolution) {}

void EstimatedMap::fuse(Frame& frame, const HelixPlanarPose& pose) {
    frame.fused = pose;
    const Eigen::Matrix3d turn = yawRotation(pose.yaw);
    const Eigen::Vector3d shift(pose.x, pose.y, 0.0);
    const Eigen::Vector3d origin = turn * frame.origin + shift;
    const Eigen::Matrix3f turn_f = turn.cast<float>();
    const Eigen::Vector3f shift_f = shift.cast<float>();
    std::vector<Eigen::Vector3f> points;
    points.reserve(frame.points.size());
    for (const Eigen::Vector3f& p : frame.points) {
        points.push_back(turn_f * p + shift_f);
    }
    mapper_.insertSurface(origin, points, frame.labels);
    std::vector<Eigen::Vector3d> hits;
    hits.reserve(frame.returns.size());
    for (const Eigen::Vector3f& p : frame.returns) {
        hits.push_back(turn * p.cast<double>() + shift);
    }
    std::vector<Eigen::Vector3d> free;
    free.reserve(frame.free.size());
    for (const Eigen::Vector3f& d : frame.free) {
        free.push_back(turn * d.cast<double>());
    }
    occupancy_.integrateScan(origin, hits, free, layers_.free_space_max_range);
    MapChanges::Frame change;
    change.origin = origin;
    change.sensor_rotation = turn * frame.rotation;
    changes_.frames.push_back(change);
}

void EstimatedMap::onFrame(const FrameObservation& o) {
    const auto t0 = std::chrono::steady_clock::now();
    // The pose of this keyframe: true, and as the back end has it now.
    const std::size_t index = frames_.size();
    const HelixPlanarPose inverse = localization_.keyframes()[index].pose.inverse();
    const Eigen::Matrix3f turn = yawRotation(inverse.yaw).cast<float>();
    const Eigen::Vector3f shift(static_cast<float>(inverse.x), static_cast<float>(inverse.y), 0.0F);
    Frame frame;
    frame.points.reserve(o.points.size());
    for (const Eigen::Vector3f& p : o.points) {
        frame.points.push_back(turn * p + shift);
    }
    frame.labels = o.label;
    frame.returns.reserve(o.returns.size());
    for (const Eigen::Vector3f& p : o.returns) {
        frame.returns.push_back(turn * p + shift);
    }
    if (layers_.carve_no_return || layers_.carve_max_range) {
        for (const Eigen::Vector3f& d : layers_.carve_no_return ? o.free_directions : o.beyond_range_directions) {
            frame.free.push_back(turn * d);
        }
    }
    frame.origin = inverse.apply(o.origin);
    frame.rotation = yawRotation(inverse.yaw) * o.sensor_rotation;
    fuse(frame, localization_.backend().pose(static_cast<int>(index)));
    frames_.push_back(std::move(frame));
    ms_ += msSince(t0);
}

std::vector<Goal> EstimatedMap::plan(const PolicyInput& input) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<HelixPlanarPose>& now = localization_.backend().graph().poses();
    bool moved = false;
    for (std::size_t k = 0; k < frames_.size() && !moved; ++k) {
        const HelixPlanarPose& f = frames_[k].fused;
        moved = std::hypot(now[k].x - f.x, now[k].y - f.y) > config_.rebuild_xy ||
                std::fabs(hesfm::helixWrapAngle(now[k].yaw - f.yaw)) > config_.rebuild_yaw;
    }
    if (moved) {
        ++builds_;
        mapper_.clearSurface();
        occupancy_ = hesfm::HelixOccupancy(occupancy_.config());
        for (std::size_t k = 0; k < frames_.size(); ++k) {
            fuse(frames_[k], now[k]);
        }
    }

    // The policy sees this map, and the robot where it believes to be: the
    // last keyframe and the motion since then.
    MapChanges changes;
    std::swap(changes, changes_);
    changes.corner_rays = input.changes->corner_rays;
    changes.range_max = input.changes->range_max;
    changes.complete = !moved;
    mapper_.takeChangedCells(changes.map_cells);
    mapper_.snapshot(snapshot_);
    PolicyInput own = input;
    own.snapshot = &snapshot_;
    own.map = &snapshot_.view;
    own.changes = &changes;
    const std::vector<LocalizationLayer::Keyframe>& keyframes = localization_.keyframes();
    const HelixPlanarPose since =
        keyframes.back().pose.between(HelixPlanarPose(input.pose.x, input.pose.y, input.pose.yaw));
    const HelixPlanarPose at = frames_.back().fused.compose(since);
    if (moves(at.between(HelixPlanarPose(input.pose.x, input.pose.y, input.pose.yaw)))) {
        own.pose.x = at.x;
        own.pose.y = at.y;
        own.pose.yaw = at.yaw;
    }
    planner_ = *static_cast<const PlannerLayers*>(input.extra);
    planner_.occupancy = &occupancy_;
    planner_.update_box_valid = false;
    // The landmarks keep their place relative to the robot.
    const HelixPlanarPose back = keyframes.back().pose.compose(frames_.back().fused.inverse());
    PlanarTransform to_true;
    to_true.x = back.x;
    to_true.y = back.y;
    to_true.yaw = back.yaw;
    for (hesfm::HelixLandmark& l : planner_.landmarks) {
        l = landmarkToTrueFrame(l, to_true);  // applies its inverse
    }
    own.extra = &planner_;
    ms_ += msSince(t0);

    std::vector<Goal> goals = policy_.plan(own);
    for (Goal& g : goals) {
        std::size_t nearest = 0;
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < frames_.size(); ++k) {
            const double d = std::hypot(frames_[k].fused.x - g.x, frames_[k].fused.y - g.y);
            if (d <= best) {  // the newest one of equals
                best = d;
                nearest = k;
            }
        }
        const HelixPlanarPose correction = keyframes[nearest].pose.compose(frames_[nearest].fused.inverse());
        if (moves(correction)) {
            const HelixPlanarPose true_goal = correction.compose(HelixPlanarPose(g.x, g.y, g.yaw));
            g.x = true_goal.x;
            g.y = true_goal.y;
            g.yaw = true_goal.yaw;
        }
    }
    return goals;
}

std::string EstimatedMap::resultJson() const {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "{\"rebuild_xy\": %.4f, \"rebuild_yaw\": %.4f, \"builds\": %d, \"frames\": %zu}",
                  config_.rebuild_xy, config_.rebuild_yaw, builds_, frames_.size());
    return buf;
}

}  // namespace helix_sim
