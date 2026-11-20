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
 * (rooted as below), the remembered best branch inserted again with gains
 * recomputed on the current map, growth while no node has a gain above
 * zero_gain or the tree has fewer than initial_iterations nodes, then the
 * FIRST EDGE of the best branch is the one goal (NBVP ranks nothing and has
 * no fallback). The rest of the branch is remembered for the next step.
 *
 * Root, as upstream (tree/exact_root, true in the defaults and the yaml):
 * the first two trees are rooted at the executed pose (upstream: the
 * odometry), every later tree at exact_root_, the planned end of the last
 * best edge returned. A path back does not update it: after a path back the
 * next trees start at the point the robot just left, and so do the retries
 * of an empty answer. The executor flies from the robot's real pose to the
 * goal the planner returns; a path back starts at the executed pose, as
 * upstream. MODIFIED for this executor: exact_root_ advances only when the
 * executor flew the edge, a refused edge leaves it (Planner::undoLastPlan).
 * exact_root=false (upstream's parameter, a --policy-set key) roots every
 * tree at the executed pose.
 *
 * The end of the mission, as upstream:
 *   - More than cutoff_iterations nodes without gain end the exploration
 *     (upstream: ros::shutdown). The plan is empty and finished() is true
 *     from then on: the executor stops with "policy_finished". This is the
 *     only place finished() is true.
 *   - More than 1000 (n + 1) iterations for n nodes give the path back to
 *     the previous point (the start of the last edge flown). With no previous
 *     point the answer is empty, a TEMPORARY failure: upstream's exploration
 *     node (interface_nbvp_rotors exploration.cpp) hovers 1 s and calls the
 *     planner again, without a bound, on a map that does not change while it
 *     hovers. Here the policy calls the planner again with a fresh tree in the
 *     same step, at most empty_retries (2000) more times. Upstream spends 1 s
 *     of hover per call; here the calls cost no mission time (a policy cannot
 *     spend time, and the protocol charges planning to no method, plan_time
 *     0); the calls of each step are logged ("tries" per cycle,
 *     "retries_total" per episode). The bound only ends a hopeless case. Only
 *     then is the plan empty, with finished() false: the executor's platform
 *     recovery (a 90 deg rotation in place; three in a row stop the episode
 *     as "no_goal"). describeJson counts these steps ("empty_unfinished") so
 *     such a stop is never read as the method's end.
 *     Why 2000: at the hardest validation start, ring_1004 st3 (a 1.4 x 3.7 m
 *     dead end, where the planar tree rarely reaches initial_iterations
 *     nodes), the first step needed 509, 530 and 185 calls (seeds 1, 2, 3);
 *     with 101 calls it would have stayed empty in all three. In the 300 s
 *     run (seed 1) the two steps after the first paths back, whose trees
 *     start at the point the robot just left (exact_root), needed 868 and
 *     90 calls; then the robot left the dead end (3.7 m from the start at
 *     38 s, 23 m at the farthest). A hopeless step costs 2001 trees (3 to 5
 *     min of wall time on the shared machine).
 *   - A goal the executor refused (not navigable, unreachable, a stall) was
 *     not flown: the planner's history and exact_root_ are set back to what
 *     they were when that step's tree started (Planner::undoLastPlan). After
 *     a refused edge of the best branch the remembered branch is forgotten,
 *     not set back: the branch it came from, inserted again from the same
 *     root, offers the same refused edge again (seen on corridor_1001 st0:
 *     one goal refused three times in a row, the executor's "stuck" stop).
 *     After a refused path back the branch stays as it was. Upstream flies
 *     every answer, so this case does not exist there.
 *
 * Known costs, kept as they are (the method's own behaviour):
 *   - The edge check sees one 0.1 m layer, [1.2, 1.3) (bbx_z = 0), and its
 *     lateral offsets reach -0.3 .. +0.2143 m (upstream's offset loop),
 *     weaker than the executor's 0.3 m clearance: an edge can pass it and end
 *     next to an obstacle; the executor then refuses the goal.
 *   - The tree stops at initial_iterations nodes once any node has a gain,
 *     however small. zero_gain cannot act as a threshold: the root gain is
 *     zero_gain, so gainFound() tests "some node has a positive gain sum".
 *     In a room that is already seen NBVP can wander on gains below 1 m^3.
 *
 * Variant (a labelled sensitivity row, off by default):
 *   on_limit=best_edge  at the failed-iteration limit, when some node has a
 *              gain, fly the first edge of the best branch instead of the
 *              path back (outcome "limit_best_edge"). The planar tree can hold
 *              too few nodes in a narrow dead end to reach initial_iterations.
 *
 * Platform adaptations (each one a --policy-set key):
 *   camera     pitch 20 deg down, 87 x 58 deg (the simulator's camera; the
 *              planes are those of CameraModel's pinhole frustum).
 *   gain_range 4.5 m, the camera range (upstream yaml: 1.5 m).
 *   lambda     0.5, exploration.yaml of upstream (code default 0.25).
 *   extension_range 1.0 m (upstream default and yaml).
 *   bbx_x, bbx_y, bbx_z  robot box 0.6 x 0.6 x 0.0 m. A box with a height
 *              would never be verified free: the camera sees at most 9 deg
 *              above the horizon, so the layer above the flight layer stays
 *              unknown near the robot, and unknown blocks an edge. The flight
 *              plane z = 1.2 m lies on a voxel face; the map queries key it
 *              as octomap does, floor(10 * 1.2) = 12, so the edge check reads
 *              the layer [1.2, 1.3) (see nbvp_map.h).
 *   overshoot  0.5 m (upstream default and yaml).
 *   planar     samples x, y uniform over the exploration box shrunk by half
 *              the robot box, z = the flight height (z_flight of the
 *              protocol), uniform yaw; nearest node and edges in the flight
 *              plane; the gain stays 3D.
 *   box        the protocol map box around the start: start x, y +- margin_xy
 *              (sim bounds margin_xy), z in [z_min, z_max] = [0, 4] m.
 *   whole_branch=true  a labelled variant (a sensitivity row only): the goal
 *              is the best node, the end of the best branch, one motion; no
 *              branch is remembered; exact_root_ becomes that node.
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
    /// tree/exact_root of upstream: later trees start at the planned end of
    /// the last best edge (true, the default and the yaml) or at the pose
    bool exact_root = true;
    /// more planner calls with a fresh tree after an empty path back in the
    /// same step (upstream: hover 1 s and ask again, no bound)
    int empty_retries = 2000;
    /// on_limit=best_edge (the variant): the best edge at the failed-iteration limit
    bool limit_best_edge = false;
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
    /// Planner calls of the last step (1 + the retries after empty paths back).
    int lastTries() const { return tries_; }
    /// True from the cutoff on (upstream's "No gain found, shutting down").
    bool finished() const override { return planner_ != nullptr && planner_->finished(); }

private:
    NbvpPolicyConfig config_;
    std::unique_ptr<nbvInspection::Planner> planner_;
    double start_x_ = 0.0;
    double start_y_ = 0.0;

    // ---- the last step ----
    int step_ = 0;
    double pose_x_ = 0.0;            ///< the executed pose of the step
    double pose_y_ = 0.0;
    nbvInspection::PlanResult last_;
    std::string reason_;             ///< why the plan is empty, else ""
    bool has_goal_ = false;
    Goal goal_;
    double edge_length_ = 0.0;       ///< [m] executed pose -> goal, straight
    int executed_ = -2;              ///< -2 = no feedback yet, -1 = not executed
    std::string rejected_;           ///< the executor's reason, "" when executed
    int tries_ = 0;                  ///< planner calls in this step
    long long iterations_step_ = 0;  ///< iterations over all of them
    bool undone_ = false;            ///< the goal was refused: undoLastPlan()

    // ---- the episode ----
    int cycles_ = 0;
    std::map<std::string, int> outcomes_;
    std::map<std::string, int> rejected_by_reason_;
    int goals_executed_ = 0;
    long long iterations_total_ = 0;
    long long nodes_total_ = 0;
    long long gain_evaluations_total_ = 0;
    int finished_step_ = -1;         ///< step of the no-gain stop, -1 = none
    int retries_total_ = 0;          ///< planner calls after an empty path back
    int retried_steps_ = 0;          ///< steps with at least one retry
    int retry_goals_ = 0;            ///< of them, steps a retry ended with a goal
    int empty_unfinished_ = 0;       ///< empty plans while finished() is false
    int undone_total_ = 0;           ///< refused goals set back
};

std::unique_ptr<Policy> makeNbvpPolicy(const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NBVP_POLICY_H
