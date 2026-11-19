/**
 * @file policies.h
 * @brief Policy registry of the HELIX teleport simulator and the trivial
 *        policies that need no planner library.
 * @author Anonymous Authors
 * @date 2026
 *
 * A planner is plugged in by deriving from helix_sim::Policy (episode.h) and
 * registering a factory under a name:
 *
 *     registerPolicy("nearest_frontier", [](const PolicyOptions& o) {
 *         return std::unique_ptr<Policy>(new NearestFrontierPolicy(o));
 *     });
 *
 * `helix_sim_benchmark run --policy <name>` then finds it. The human replay
 * is not a policy: it is the `replay-human` subcommand.
 *
 * Built in: random (here); helix_full, abl_p4, abl_p3p4, abl_p2p3p4,
 * abl_p1p2p3, helix_surface and entropy_ig (helix_policy.h);
 * nearest_frontier and fuel_style (baselines.h); ssmi (ssmi_policy.h);
 * nbvp (nbvp_policy.h).
 */

#ifndef HESFM_HELIX_SIM_POLICIES_H
#define HESFM_HELIX_SIM_POLICIES_H

#include "helix_sim/episode.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

/// What a policy factory gets. `params` are the "--policy-set key=value"
/// pairs of the command line; a policy must reject a key it does not know.
struct PolicyOptions {
    const SimConfig* config = nullptr;          ///< protocol (camera, budgets)
    std::map<std::string, std::string> params;  ///< sorted
    std::string* error = nullptr;               ///< filled when the factory returns nullptr
};

using PolicyFactory = std::function<std::unique_ptr<Policy>(const PolicyOptions&)>;

/// Add or replace a policy. The built-in ones are registered already.
void registerPolicy(const std::string& name, PolicyFactory factory);

/// Registered names, sorted.
std::vector<std::string> policyNames();

/// A new policy, or nullptr with `error` filled (unknown name, bad parameter).
std::unique_ptr<Policy> makePolicy(const std::string& name, const PolicyOptions& options,
                                   std::string* error = nullptr);

// =============================================================================
// random
// =============================================================================

struct RandomPolicyConfig {
    double radius = 3.0;   ///< [m] goals are uniform in this disc around the robot
    int candidates = 64;   ///< goals proposed per step, in random order
};

/// The lower bound: goals drawn uniformly in a disc around the robot, with a
/// uniform yaw. The policy does not know which positions are navigable, so
/// it proposes `candidates` draws and the executor takes the first one that
/// is navigable and reachable. The executed goal is therefore uniform over
/// the navigable, reachable, non-stall poses of the disc (up to the snap).
class RandomPolicy : public Policy {
public:
    RandomPolicy() = default;
    explicit RandomPolicy(const RandomPolicyConfig& config) : config_(config) {}

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return "random"; }
    std::string describeJson() const override;

    const RandomPolicyConfig& config() const { return config_; }

private:
    RandomPolicyConfig config_;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_POLICIES_H
