/**
 * @file nbvp_policy.h
 * @brief NBVP (Bircher et al., "Receding Horizon Next-Best-View Planner for
 *        3D Exploration", ICRA 2016) as a policy of the HELIX teleport
 *        simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * The planner is the released code ported to plain C++ (nbvp/, Apache-2.0,
 * see nbvp/NOTICE). This wrapper and the map adapter (nbvp_map.h) are ours.
 *
 * One planning step = one call of the upstream planner service: a new tree
 * rooted at the executed pose, the remembered best branch inserted again with
 * gains recomputed on the current map, growth while no node has a gain above
 * zero_gain or the tree has fewer than initial_iterations nodes, then the
 * FIRST EDGE of the best branch is the one goal (NBVP ranks nothing and has
 * no fallback). The rest of the branch is remembered for the next step.
 * More than cutoff_iterations nodes without gain end the exploration: every
 * plan from then on is empty (the executor's "no_goal" stop). More than
 * 1000 (n + 1) iterations for n nodes give the path back to the previous
 * point (the start of the last edge flown), or nothing when there is none.
 *
 * Platform adaptations (each one a --policy-set key):
 *   camera     pitch 20 deg down, 87 x 58 deg (the simulator's camera; the
 *              planes are those of CameraModel's pinhole frustum).
 *   gain_range 4.5 m, the camera range (upstream yaml: 1.5 m).
 *   lambda     0.5, exploration.yaml of upstream (code default 0.25).
 *   extension_range 1.0 m (upstream default and yaml).
 *   bbx_x, bbx_y, bbx_z  robot box 0.6 x 0.6 x 0.0 m. A box with a height
 *              would never be verified free: the camera sees at most 9 deg
 *              above the horizon, so the layer above 1.25 m near the start
 *              stays unknown, and unknown blocks an edge. The flight plane
 *              z = 1.2 m lies in the voxel layer [1.1, 1.2).
 *   overshoot  0.5 m (upstream default and yaml).
 *   planar     samples x, y uniform over the exploration box shrunk by half
 *              the robot box, z = the flight height (z_flight of the
 *              protocol), uniform yaw; nearest node and edges in the flight
 *              plane; the gain stays 3D.
 *   box        the protocol map box around the start: start x, y +- margin_xy
 *              (sim bounds margin_xy), z in [z_min, z_max] = [0, 4] m.
 *   root       the executed pose of every step (upstream roots the tree at
 *              the planned end of the last edge, stale after a snap, a cut
 *              or a path back).
 *   whole_branch=true  a labelled variant (a sensitivity row only): the goal
 *              is the best node, the end of the best branch, one motion; no
 *              branch is remembered.
 * The executor flies the oracle A* path to the goal (upstream: the straight
 * edge with the yaw interpolated); the edge was verified free on the map.
 *
 * Random numbers: the episode's policy stream (PolicyInput::rng).
 */

#ifndef HESFM_HELIX_SIM_NBVP_POLICY_H
#define HESFM_HELIX_SIM_NBVP_POLICY_H

#include "helix_sim/episode.h"
#include "helix_sim/nbvp/nbvp_planner.h"
#include "helix_sim/policies.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

struct NbvpPolicyConfig {
    double gain_range = 4.5;        ///< [m]
    double lambda = 0.5;            ///< degressive coefficient [1/m]
    double extension_range = 1.0;   ///< [m]
    double bbx_x = 0.6;             ///< robot box [m]
    double bbx_y = 0.6;
    double bbx_z = 0.0;
    double overshoot = 0.5;         ///< [m]
    int initial_iterations = 15;
    int cutoff_iterations = 200;
    double zero_gain = 0.0;
    double margin_xy = 12.0;        ///< [m] half side of the box around the start
    double z_min = 0.0;             ///< [m]
    double z_max = 4.0;             ///< [m]
    double z_flight = 1.2;          ///< [m] the plane of the tree
    double cam_pitch_deg = 20.0;    ///< positive = down
    double cam_hfov_deg = 87.0;
    double cam_vfov_deg = 58.0;
    bool whole_branch = false;
};

/// The defaults with the camera, the flight height and margin_xy of `config`.
NbvpPolicyConfig nbvpConfigFrom(const SimConfig& config);

/// Apply the --policy-set keys. Returns false with `error` set for an unknown
/// key, a bad value or an inconsistent configuration.
bool applyNbvpParams(const std::map<std::string, std::string>& params, NbvpPolicyConfig& config,
                     std::string* error = nullptr);

/// The upstream parameters of a configuration with the exploration box
/// around (start_x, start_y).
nbvInspection::Params nbvpParams(const NbvpPolicyConfig& config, double start_x, double start_y);

class NbvpPolicy : public Policy {
public:
    explicit NbvpPolicy(const NbvpPolicyConfig& config = NbvpPolicyConfig());

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return "nbvp"; }
    void onCycle(const CycleFeedback& feedback) override;
    std::string describeJson() const override;
    std::string cycleJson() const override;

    const NbvpPolicyConfig& config() const { return config_; }
    /// nullptr before the first plan() (the box needs the start pose).
    const nbvInspection::Planner* planner() const { return planner_.get(); }
    const nbvInspection::PlanResult& lastResult() const { return last_; }
    bool finished() const { return planner_ != nullptr && planner_->finished(); }

private:
    NbvpPolicyConfig config_;
    std::unique_ptr<nbvInspection::Planner> planner_;
    double start_x_ = 0.0;
    double start_y_ = 0.0;

    // ---- the last step ----
    int step_ = 0;
    nbvInspection::PlanResult last_;
    std::string reason_;             ///< why the plan is empty, else ""
    bool has_goal_ = false;
    Goal goal_;
    double edge_length_ = 0.0;       ///< [m] root -> goal, straight
    int executed_ = -2;              ///< -2 = no feedback yet, -1 = not executed
    std::string rejected_;           ///< the executor's reason, "" when executed

    // ---- the episode ----
    int cycles_ = 0;
    std::map<std::string, int> outcomes_;
    std::map<std::string, int> rejected_by_reason_;
    int goals_executed_ = 0;
    long long iterations_total_ = 0;
    long long nodes_total_ = 0;
    long long gain_evaluations_total_ = 0;
    int finished_step_ = -1;         ///< step of the no-gain stop, -1 = none
};

std::unique_ptr<Policy> makeNbvpPolicy(const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NBVP_POLICY_H
