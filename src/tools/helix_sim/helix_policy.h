/**
 * @file helix_policy.h
 * @brief HELIX as a simulator policy: hesfm::HelixPlanner behind the Policy
 *        interface, its ablations, and the entropy baseline.
 * @author Anonymous Authors
 * @date 2026
 *
 * Planner parameters, in this order:
 *   1. config/helix_params.yaml (SimConfig::helix_params_path), the file of
 *      the live node; without a file, the library defaults;
 *   2. the protocol-forced keys (SimConfig::helix_forced, the "helix.forced"
 *      section of the simulator YAML), then the target memory of the
 *      simulator (sim.target_memory: target_memory_radius and
 *      target_max_attempts);
 *   3. command-line overrides (SimConfig::helix_overrides, "--set helix.k=v");
 *   4. the method: the tier switches, whether the planner gets the object
 *      landmarks, whether it gets the free-space layer, and which uncertainty
 *      signal it reads. A method-owned key in (3) is an error.
 *
 * Methods (the --policy names):
 *   helix_full     P1 P2 P3 P4, landmarks, free space
 *   abl_p4         P4 only: frontiers, scored by the full utility
 *   abl_p3p4       P3 P4, no landmarks ("utility only, no object layer")
 *   abl_p2p3p4     P2 P3 P4, landmarks
 *   abl_p1p2p3     P1 P2 P3, landmarks (no frontier tier)
 *   helix_surface  P1 P2 P3 P4, landmarks, NO free-space layer: the legacy
 *                  surface-only semantics of the planner
 *   entropy_ig     P3 P4, no landmarks, on a copy of the map view in which
 *                  the vacuity of every cell is its normalised class-posterior
 *                  entropy (the total-entropy signal on identical input). It
 *                  differs from abl_p3p4 in the uncertainty signal only.
 *
 * Frames: the planner runs in the true frame (see layers.h). Its robot pose
 * is PolicyInput::pose at the flight height, its clock is the simulated time,
 * and the landmarks are PlannerLayers::landmarks.
 *
 * Target memory (hesfm::HelixTargetMemory). Every method that plans on
 * clusters (HELIX tiers 3 and 4, nearest_frontier, fuel_style) follows the
 * same two rules after each planning step (targetOutcome()):
 *   - the goal was executed, or refused as a stall (the robot stood at that
 *     viewpoint and the target is still there): one attempt at its target;
 *     after target_max_attempts attempts the target is blocked;
 *   - the goal was refused as not navigable: its target is blocked at once.
 * A blocked target's cluster is skipped. The two parameters are the planner
 * keys target_memory_radius and target_max_attempts of the configuration that
 * all these methods load, so no method can differ.
 */

#ifndef HESFM_HELIX_SIM_HELIX_POLICY_H
#define HESFM_HELIX_SIM_HELIX_POLICY_H

#include "helix_sim/episode.h"
#include "helix_sim/layers.h"
#include "helix_sim/policies.h"
#include "helix_sim/sim_config.h"
#include "helix_sim/localization.h"

#include "hesfm/helix_planner.h"
#include "hesfm/helix_usable_planner.h"

#include <array>
#include <map>
#include <ostream>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Methods and configuration
// =============================================================================

struct HelixMethod {
    std::string name = "helix_full";
    bool p1 = true;
    bool p2 = true;
    bool p3 = true;
    bool p4 = true;
    bool landmarks = true;        ///< the planner gets the object landmarks
    bool free_space = true;       ///< the planner gets the free-space layer
    bool entropy_signal = false;  ///< vacuity := normalised class entropy
};

/// The method of a --policy name; false if the name is not a HELIX method.
bool findHelixMethod(const std::string& name, HelixMethod& method);

/// Names of the HELIX methods, in the order of the file header.
std::vector<std::string> helixMethodNames();

struct HelixPolicyConfig {
    HelixMethod method;
    hesfm::HelixPlannerConfig planner;
    double map_resolution = 0.05;  ///< must equal the mapper's resolution
    bool use_occupancy = true;     ///< the "use_occupancy" key (and method.free_space)
    /// The forced keys and the overrides that were applied, in order.
    KeyValueList applied;
};

/// Apply one flat key of config/helix_params.yaml (`value` is YAML text).
/// Keys that only concern the ROS node are accepted and ignored.
bool applyHelixKey(HelixPolicyConfig& config, const std::string& key, const std::string& value,
                   std::string* error = nullptr);

/// The planner configuration of a run for `method_name` (steps 1-4 above).
/// Also used by the frontier baselines, which share the clustering and the
/// viewpoint validity of HELIX; for those pass any HELIX method name.
bool loadHelixPolicyConfig(const SimConfig& config, const std::string& method_name,
                           HelixPolicyConfig& out, std::string* error = nullptr);

/// Planner parameters as one JSON object.
std::string helixPlannerConfigJson(const HelixPolicyConfig& config);

/// Name of a goal type in the logs: loop_closure, object_reobservation,
/// semantic_uncertainty, frontier.
const char* helixGoalTypeName(hesfm::HelixGoalType type);

/// What the executor's verdict on one examined goal means for the target of
/// that goal (the two target-memory rules of the file header).
enum class TargetOutcome {
    NONE,     ///< nothing to remember (invalid, unreachable)
    ATTEMPT,  ///< executed, or refused as a stall: one attempt
    REFUSED,  ///< refused as not navigable: blocked at once
};

/// `examined` is one entry of CycleFeedback::examined ("" = executed).
TargetOutcome targetOutcome(const std::string& examined);

/// {"targets": n, "blocked": m} for the cycle log.
std::string targetMemoryJson(const hesfm::HelixTargetMemory& memory);

/// {"radius", "max_attempts", "targets", "blocked", "blocked_clusters"} for the
/// result: the parameters, the remembered and the blocked targets at the end
/// of the episode, and the clusters skipped over all planning steps.
std::string targetMemoryResultJson(const hesfm::HelixTargetMemory& memory,
                                   long long blocked_clusters);

/// Apply "key=value;key=value" to a goal rule: rule, tolerance, interval,
/// max_delay, max_deviation, trace_factor, priority, max_views, judged, side_view, revisit_spacing,
/// path_margin, min_overlap, q_xy, q_psi, q_turn, schedule, decline, look_share,
/// twice, detour, rerank, followers, path_loops, may_fail, know_time, ...
bool parseGoalRule(const std::string& text, hesfm::HelixUsablePlannerConfig& config,
                   std::string& error);

/// A copy of `map` in which the vacuity of every cell is its entropy.
/// Cells are inserted in sorted key order.
hesfm::HelixMapView entropySignalView(const hesfm::HelixMapView& map);

// =============================================================================
// Policy
// =============================================================================

class EstimatedMap;

class HelixPolicy : public Policy {
public:
    explicit HelixPolicy(const HelixPolicyConfig& config);

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return config_.method.name; }
    void onCycle(const CycleFeedback& feedback) override;
    std::string describeJson() const override;
    std::string cycleJson() const override;
    std::string cycleVolatileJson() const override;
    bool finished() const override { return host_ != nullptr && host_->finished(); }

    /// Rank the goals by usable map per second, or by one of its baselines
    /// (hesfm::HelixUsablePlanner), with the uncertainty of this localisation
    /// layer, which must outlive the policy. Call it before the first plan().
    /// `mission_time` [s] is the time budget (0: none).
    void setGoalRule(const hesfm::HelixUsablePlannerConfig& rule,
                     const LocalizationLayer& localization, double mission_time);

    /// Another explorer of the simulator chooses the goals. The goal rule looks
    /// back on the way to the first one of them, the others wait behind it in
    /// their own order. Call it after setGoalRule().
    void setHost(std::unique_ptr<Policy> host) { host_ = std::move(host); }

    /// The policy plans on this map (estimated_map.h), not on the one with the
    /// true poses: the goal rule then takes its poses.
    void setEstimatedMap(const EstimatedMap& map) { estimated_ = &map; }
    /// Write what stands behind every decision of the goal rule, for figures.
    void setExplain(std::ostream& out) { explain_ = &out; }

    const HelixPolicyConfig& config() const { return config_; }
    const hesfm::HelixPlanner& planner() const { return planner_; }
    /// Statistics and ranked candidates of the last plan().
    const hesfm::HelixPlanStats& lastStats() const { return stats_; }
    const std::vector<hesfm::HelixCandidate>& lastCandidates() const { return candidates_; }

private:
    /// The goals of the host as candidates_.
    void askHost(const PolicyInput& input);
    /// The goal of the host that the executor would fly: its first one that is not where the robot is.
    int nextOfHost(const PolicyInput& input, const hesfm::HelixOccupancy& occupancy) const;
    /// Pass on what became of the goals of the host.
    void tellHost(const CycleFeedback& feedback);
    /// Replace candidates_ by the ranking of the goal rule.
    void applyGoalRule(const PolicyInput& input, const hesfm::HelixMapView& map,
                       const hesfm::HelixOccupancy& occupancy);

    HelixPolicyConfig config_;
    hesfm::HelixPlanner planner_;

    // ---- goal rule ----
    std::unique_ptr<hesfm::HelixUsablePlanner> rule_;
    const LocalizationLayer* localization_ = nullptr;
    const EstimatedMap* estimated_ = nullptr;
    int builds_ = 0;               ///< of that map, as the rule knows it
    std::ostream* explain_ = nullptr;
    double mission_time_ = 0.0;
    hesfm::HelixUsablePlannerStats rule_stats_;
    std::vector<hesfm::HelixMotionGoal> ranked_;  ///< in the order of candidates_
    int revisits_ = 0;                            ///< executed goals of the revisit search
    int glances_ = 0;                             ///< and those that look at an old place on the way
    double revisit_time_ = 0.0;                   ///< [s] predicted time of those
    std::unique_ptr<Policy> host_;
    std::vector<Goal> host_goals_;                ///< of the last planning step
    std::vector<int> host_index_;                 ///< of candidates_ in host_goals_, -1 for a revisit

    // ---- last planning step ----
    hesfm::HelixPlanStats stats_;
    std::vector<hesfm::HelixCandidate> candidates_;
    int landmarks_given_ = 0;
    bool used_free_space_ = false;
    int executed_ = -1;

    // ---- episode totals ----
    int cycles_ = 0;
    int cycles_with_lc_active_ = 0;
    int lc_activations_ = 0;
    std::array<int, 4> lc_endings_{{0, 0, 0, 0}};  ///< indexed by HelixLcEnd
    std::array<hesfm::HelixTierStats, hesfm::kHelixNumGoalTypes> totals_;
    std::array<int, hesfm::kHelixNumGoalTypes> executed_by_type_{{0, 0, 0, 0}};
    long long landmarks_given_total_ = 0;
    long long blocked_vacuity_total_ = 0;   ///< clusters skipped by the target memory
    long long blocked_frontier_total_ = 0;
};

/// Factory used by the policy registry for every HELIX method name.
std::unique_ptr<Policy> makeHelixPolicy(const std::string& method_name,
                                        const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_HELIX_POLICY_H
