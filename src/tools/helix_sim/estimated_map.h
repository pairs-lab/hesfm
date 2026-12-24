/**
 * @file estimated_map.h
 * @brief The map a robot really has: built with the poses it estimates.
 * @author Anonymous Authors
 * @date 2026
 *
 * The other layers of the simulator keep the true pose. This one fuses the
 * same frames at the poses of the back end (LocalizationLayer) into a surface
 * map and a free-space layer of its own. A loop closure moves the poses: when
 * a fused frame has moved by more than `rebuild_xy` or `rebuild_yaw`, both
 * maps are built again before the next plan.
 *
 * It wraps a policy, which then plans in the frame of this map, from the pose
 * the robot believes to have. A goal goes back to the simulator through the
 * keyframe nearest to it, p_true = T_k E_k^-1 p: the robot reaches the place
 * the map shows there, because it follows the map on its way.
 */

#ifndef HESFM_HELIX_SIM_ESTIMATED_MAP_H
#define HESFM_HELIX_SIM_ESTIMATED_MAP_H

#include "helix_sim/episode.h"
#include "helix_sim/layers.h"
#include "helix_sim/localization.h"
#include "helix_sim/mapper_adapter.h"

#include "hesfm/helix_occupancy.h"

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <vector>

namespace helix_sim {

struct EstimatedMapConfig {
    double rebuild_xy = 0.03;    ///< [m]
    double rebuild_yaw = 0.005;  ///< [rad], 3 cm at 6 m
};

class EstimatedMap : public FrameObserver, public Policy {
public:
    /// `localization` must see every frame before this layer. `mapper` must
    /// have the light map on. All references must outlive the object.
    EstimatedMap(const EstimatedMapConfig& config, const MapperSettings& mapper, const MapBounds& bounds,
                 const LayersConfig& layers, const LocalizationLayer& localization, Policy& policy);

    void onFrame(const FrameObservation& observation) override;

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return policy_.name(); }
    void onCycle(const CycleFeedback& feedback) override { policy_.onCycle(feedback); }
    std::string describeJson() const override { return policy_.describeJson(); }
    std::string cycleJson() const override { return policy_.cycleJson(); }
    std::string cycleVolatileJson() const override { return policy_.cycleVolatileJson(); }
    bool finished() const override { return policy_.finished(); }

    /// The pose a frame is fused with, and how often the maps were built.
    const hesfm::HelixPlanarPose& pose(int frame) const { return frames_[static_cast<std::size_t>(frame)].fused; }
    int builds() const { return builds_; }
    double ms() const { return ms_; }
    std::string resultJson() const;

private:
    struct Frame {
        // planar body frame, z = height in the map
        std::vector<Eigen::Vector3f> points;
        std::vector<uint8_t> labels;
        std::vector<Eigen::Vector3f> returns;
        std::vector<Eigen::Vector3f> free;  ///< directions
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();  ///< sensor -> body
        hesfm::HelixPlanarPose fused;
    };

    void fuse(Frame& frame, const hesfm::HelixPlanarPose& pose);

    EstimatedMapConfig config_;
    LayersConfig layers_;
    const LocalizationLayer& localization_;
    Policy& policy_;
    MapperAdapter mapper_;
    hesfm::HelixOccupancy occupancy_;
    std::vector<Frame> frames_;
    MapSnapshot snapshot_;
    MapChanges changes_;
    PlannerLayers planner_;
    int builds_ = 0;
    double ms_ = 0.0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_ESTIMATED_MAP_H
