/**
 * @file policies.cpp
 * @brief Policy registry and the random policy.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/policies.h"

#include "helix_sim/baselines.h"
#include "helix_sim/helix_policy.h"
#include "helix_sim/nbvp_policy.h"
#include "helix_sim/ssmi_policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace helix_sim {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool parseNumber(const std::string& text, double& value) {
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return !text.empty() && end != nullptr && *end == '\0' && std::isfinite(value);
}

std::unique_ptr<Policy> makeRandom(const PolicyOptions& options) {
    RandomPolicyConfig config;
    for (const auto& kv : options.params) {
        double value = 0.0;
        const bool number = parseNumber(kv.second, value);
        if (kv.first == "radius" && number && value > 0.0) {
            config.radius = value;
        } else if (kv.first == "candidates" && number && value >= 1.0) {
            config.candidates = static_cast<int>(value);
        } else {
            if (options.error != nullptr) {
                *options.error = "random: bad parameter " + kv.first + "=" + kv.second +
                                 " (radius > 0, candidates >= 1)";
            }
            return nullptr;
        }
    }
    return std::unique_ptr<Policy>(new RandomPolicy(config));
}

std::map<std::string, PolicyFactory>& registry() {
    static std::map<std::string, PolicyFactory> policies = [] {
        std::map<std::string, PolicyFactory> built = {
            {"random", makeRandom},
            {"nearest_frontier", makeNearestFrontierPolicy},
            {"fuel_style", makeFuelStylePolicy},
            {"ssmi", makeSsmiPolicy},
            {"nbvp", makeNbvpPolicy},
        };
        // HELIX, its ablations and the entropy baseline.
        for (const std::string& method : helixMethodNames()) {
            built[method] = [method](const PolicyOptions& options) {
                return makeHelixPolicy(method, options);
            };
        }
        return built;
    }();
    return policies;
}

}  // namespace

void registerPolicy(const std::string& name, PolicyFactory factory) {
    registry()[name] = std::move(factory);
}

std::vector<std::string> policyNames() {
    std::vector<std::string> names;
    for (const auto& kv : registry()) {
        names.push_back(kv.first);
    }
    return names;
}

std::unique_ptr<Policy> makePolicy(const std::string& name, const PolicyOptions& options,
                                   std::string* error) {
    const auto it = registry().find(name);
    if (it == registry().end()) {
        if (error != nullptr) {
            *error = "unknown policy \"" + name + "\" (known:";
            for (const std::string& known : policyNames()) {
                *error += " " + known;
            }
            *error += ")";
        }
        return nullptr;
    }
    PolicyOptions with_error = options;
    std::string factory_error;
    with_error.error = &factory_error;
    std::unique_ptr<Policy> policy = it->second(with_error);
    if (!policy && error != nullptr) {
        *error = factory_error.empty() ? "policy \"" + name + "\" could not be built"
                                       : factory_error;
    }
    return policy;
}

// =============================================================================
// random
// =============================================================================

std::vector<Goal> RandomPolicy::plan(const PolicyInput& input) {
    std::vector<Goal> goals;
    if (input.rng == nullptr) {
        return goals;
    }
    goals.reserve(static_cast<std::size_t>(config_.candidates));
    for (int i = 0; i < config_.candidates; ++i) {
        // Three draws per goal, always in this order.
        const double r = config_.radius * std::sqrt(input.rng->uniform());
        const double bearing = input.rng->uniform(-kPi, kPi);
        const double yaw = input.rng->uniform(-kPi, kPi);
        Goal g;
        g.x = input.pose.x + r * std::cos(bearing);
        g.y = input.pose.y + r * std::sin(bearing);
        g.z = input.pose.z;
        g.yaw = yaw;
        g.type = "random";
        g.score = 0.0;
        goals.push_back(g);
    }
    return goals;
}

std::string RandomPolicy::describeJson() const {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "{\"radius\": %.3f, \"candidates\": %d}", config_.radius,
                  config_.candidates);
    return buf;
}

}  // namespace helix_sim
