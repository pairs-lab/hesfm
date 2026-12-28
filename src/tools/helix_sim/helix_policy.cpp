/**
 * @file helix_policy.cpp
 * @brief HELIX as a simulator policy.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/helix_policy.h"

#include "helix_sim/estimated_map.h"
#include "helix_sim/executor.h"
#include "helix_sim/json_min.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>

namespace helix_sim {

namespace {

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

template <typename T>
bool parseValue(const std::string& text, T& out) {
    try {
        out = YAML::Load(text).as<T>();
        return true;
    } catch (const YAML::Exception&) {
        return false;
    }
}

const std::vector<HelixMethod>& methods() {
    static const std::vector<HelixMethod> table = [] {
        std::vector<HelixMethod> t;
        auto add = [&t](const char* name, bool p1, bool p2, bool p3, bool p4, bool landmarks,
                        bool free_space, bool entropy) {
            HelixMethod m;
            m.name = name;
            m.p1 = p1;
            m.p2 = p2;
            m.p3 = p3;
            m.p4 = p4;
            m.landmarks = landmarks;
            m.free_space = free_space;
            m.entropy_signal = entropy;
            t.push_back(m);
        };
        //   name             P1     P2     P3     P4     lmk    free   entropy
        add("helix_full",     true,  true,  true,  true,  true,  true,  false);
        add("abl_p4",         false, false, false, true,  false, true,  false);
        add("abl_p3p4",       false, false, true,  true,  false, true,  false);
        add("abl_p2p3p4",     false, true,  true,  true,  true,  true,  false);
        add("abl_p1p2p3",     true,  true,  true,  false, true,  true,  false);
        add("helix_surface",  true,  true,  true,  true,  true,  false, false);
        add("entropy_ig",     false, false, true,  true,  false, true,  true);
        add("abl_p1p2p4",     true,  true,  false, true,  true,  true,  false);
        add("helix_entropy",  true,  true,  true,  true,  true,  true,  true);
        return t;
    }();
    return table;
}

const char* lcEndName(hesfm::HelixLcEnd end) {
    switch (end) {
        case hesfm::HelixLcEnd::NONE:
            return "none";
        case hesfm::HelixLcEnd::CLEARED:
            return "cleared";
        case hesfm::HelixLcEnd::REACHED:
            return "reached";
        case hesfm::HelixLcEnd::TIMEOUT:
            return "timeout";
    }
    return "none";
}

std::string tierJson(const hesfm::HelixTierStats& t) {
    std::ostringstream o;
    o << "{\"generated\": " << t.generated << ", \"valid\": " << t.valid
      << ", \"proposed\": " << t.proposed << ", \"returned\": " << t.returned
      << ", \"rejected\": {\"invalid_viewpoint\": " << t.rejected_invalid
      << ", \"risk_gate\": " << t.rejected_risk << ", \"non_finite\": " << t.rejected_nonfinite
      << ", \"duplicate\": " << t.rejected_duplicate
      << ", \"at_robot\": " << t.rejected_at_robot << "}}";
    return o.str();
}

std::string tiersJson(const std::array<hesfm::HelixTierStats, hesfm::kHelixNumGoalTypes>& tiers) {
    std::string out = "{";
    for (int i = 0; i < hesfm::kHelixNumGoalTypes; ++i) {
        out += std::string(i ? ", " : "") + "\"" +
               helixGoalTypeName(static_cast<hesfm::HelixGoalType>(i)) + "\": " +
               tierJson(tiers[static_cast<std::size_t>(i)]);
    }
    return out + "}";
}

std::string termsJson(const hesfm::HelixTerms& t) {
    return "{\"ig\": " + fixed(t.ig, 6) + ", \"sn\": " + fixed(t.sn, 6) + ", \"tr\": " +
           fixed(t.tr, 6) + ", \"ur\": " + fixed(t.ur, 6) + ", \"mc\": " + fixed(t.mc, 6) +
           ", \"risk\": " + fixed(t.risk, 6) + ", \"c3d\": " + fixed(t.c3d, 6) +
           ", \"total\": " + fixed(t.total, 6) + ", \"ig_unknown\": " + fixed(t.ig_unknown, 6) +
           ", \"time\": " + fixed(t.time, 4) + ", \"frames\": " + std::to_string(t.frames) + "}";
}

std::string listJson(const std::vector<double>& values, int digits) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i ? ", " : "") + fixed(values[i], digits);
    }
    return out + "]";
}

double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.linear().col(0);
    return std::atan2(heading.y(), heading.x());
}

}  // namespace

// =============================================================================
// Methods and configuration
// =============================================================================

bool findHelixMethod(const std::string& name, HelixMethod& method) {
    for (const HelixMethod& m : methods()) {
        if (m.name == name) {
            method = m;
            return true;
        }
    }
    return false;
}

std::vector<std::string> helixMethodNames() {
    std::vector<std::string> names;
    for (const HelixMethod& m : methods()) {
        names.push_back(m.name);
    }
    return names;
}

const char* helixGoalTypeName(hesfm::HelixGoalType type) {
    switch (type) {
        case hesfm::HelixGoalType::LOOP_CLOSURE:
            return "loop_closure";
        case hesfm::HelixGoalType::OBJECT_REOBSERVATION:
            return "object_reobservation";
        case hesfm::HelixGoalType::SEMANTIC_UNCERTAINTY:
            return "semantic_uncertainty";
        case hesfm::HelixGoalType::FRONTIER:
            return "frontier";
    }
    return "frontier";
}

bool applyHelixKey(HelixPolicyConfig& config, const std::string& key, const std::string& value,
                   std::string* error) {
    // Keys of config/helix_params.yaml that only concern the ROS node. The
    // simulator's free-space layer is shared by every method and is
    // configured in the simulator YAML, not here.
    static const std::set<std::string> node_only = {
        "planning_period", "map_frame", "robot_frame", "pose_timeout", "landmark_timeout",
        "occupancy_resolution", "occupancy_max_range", "occupancy_min_range",
        "occupancy_stride", "occupancy_period", "occupancy_tf_timeout",
        "occupancy_log_odds_hit", "occupancy_log_odds_miss", "occupancy_log_odds_min",
        "occupancy_log_odds_max", "occupancy_threshold"};
    if (node_only.count(key) > 0) {
        return true;
    }
    hesfm::HelixPlannerConfig& p = config.planner;
    hesfm::HelixUtilityConfig& u = p.utility;
    bool known = true;
    bool ok = false;
    if (key == "map_resolution") ok = parseValue(value, config.map_resolution);
    else if (key == "use_occupancy") ok = parseValue(value, config.use_occupancy);
    else if (key == "max_goals") ok = parseValue(value, p.max_goals);
    else if (key == "risk_gate") ok = parseValue(value, p.risk_gate);
    else if (key == "min_goal_dist") ok = parseValue(value, p.min_goal_dist);
    else if (key == "min_goal_yaw") ok = parseValue(value, p.min_goal_yaw);
    else if (key == "target_memory_radius") {
        ok = parseValue(value, p.target_memory_radius) && p.target_memory_radius >= 0.0;
    }
    else if (key == "target_max_attempts") {
        ok = parseValue(value, p.target_max_attempts) && p.target_max_attempts >= 0;
    }
    else if (key == "enable_p1") ok = parseValue(value, p.enable_p1);
    else if (key == "enable_p2") ok = parseValue(value, p.enable_p2);
    else if (key == "enable_p3") ok = parseValue(value, p.enable_p3);
    else if (key == "enable_p4") ok = parseValue(value, p.enable_p4);
    else if (key == "tau_lc") ok = parseValue(value, p.tau_lc);
    else if (key == "lc_standoff") ok = parseValue(value, p.lc_standoff);
    else if (key == "lc_cooldown") ok = parseValue(value, p.lc_cooldown);
    else if (key == "lc_reach_dist") ok = parseValue(value, p.lc_reach_dist);
    else if (key == "lc_reach_yaw") ok = parseValue(value, p.lc_reach_yaw);
    else if (key == "lc_timeout") ok = parseValue(value, p.lc_timeout);
    else if (key == "tau_obs") ok = parseValue(value, p.tau_obs);
    else if (key == "reobs_standoff") ok = parseValue(value, p.reobs_standoff);
    else if (key == "num_ring_viewpoints") ok = parseValue(value, p.num_ring_viewpoints);
    else if (key == "tau_vacuity") ok = parseValue(value, p.tau_vacuity);
    else if (key == "coarse_factor") ok = parseValue(value, p.coarse_factor);
    else if (key == "cluster_radius") ok = parseValue(value, p.cluster_radius);
    else if (key == "min_cluster_size") ok = parseValue(value, p.min_cluster_size);
    else if (key == "max_clusters") ok = parseValue(value, p.max_clusters);
    else if (key == "frontier_z_below") ok = parseValue(value, p.frontier_z_below);
    else if (key == "frontier_z_above") ok = parseValue(value, p.frontier_z_above);
    else if (key == "frontier_cluster_radius") ok = parseValue(value, p.frontier_cluster_radius);
    else if (key == "min_frontier_cluster") ok = parseValue(value, p.min_frontier_cluster);
    else if (key == "frontier_standoff_factors") ok = parseValue(value, p.frontier_standoff_factors);
    else if (key == "frontier_standoff_factor") ok = parseValue(value, p.frontier_standoff_factor);
    else if (key == "frontier_free_cost") ok = parseValue(value, p.frontier_free_cost);
    else if (key == "bonus_lc") ok = parseValue(value, p.bonus_lc);
    else if (key == "bonus_reobs") ok = parseValue(value, p.bonus_reobs);
    else if (key == "bonus_vacuity") ok = parseValue(value, p.bonus_vacuity);
    else if (key == "bonus_frontier") ok = parseValue(value, p.bonus_frontier);
    else if (key == "dedup_dist") ok = parseValue(value, p.dedup_dist);
    else if (key == "dedup_yaw") ok = parseValue(value, p.dedup_yaw);
    else if (key == "w_ig") ok = parseValue(value, u.weights.w_ig);
    else if (key == "w_sn") ok = parseValue(value, u.weights.w_sn);
    else if (key == "w_tr") ok = parseValue(value, u.weights.w_tr);
    else if (key == "w_ur") ok = parseValue(value, u.weights.w_ur);
    else if (key == "w_mc") ok = parseValue(value, u.weights.w_mc);
    else if (key == "w_risk") ok = parseValue(value, u.weights.w_risk);
    else if (key == "w_3d") ok = parseValue(value, u.weights.w_3d);
    else if (key == "sensor_range") ok = parseValue(value, u.sensor.range);
    else if (key == "sensor_fov_h") ok = parseValue(value, u.sensor.fov_h);
    else if (key == "sensor_fov_v") ok = parseValue(value, u.sensor.fov_v);
    else if (key == "num_rays") ok = parseValue(value, u.sensor.num_rays);
    else if (key == "mount_pitch_down") ok = parseValue(value, u.sensor.mount_pitch_down);
    else if (key == "mount_offset") {
        std::vector<double> offset;
        ok = parseValue(value, offset) && offset.size() == 3;
        if (ok) {
            u.sensor.mount_offset = Eigen::Vector3d(offset[0], offset[1], offset[2]);
        }
    }
    else if (key == "task_relevance") ok = parseValue(value, u.task_relevance);
    else if (key == "obs_decay") ok = parseValue(value, u.obs_decay);
    else if (key == "repeat_decay") {
        // gamma_o in (0, 1]; 1 switches the discount off.
        ok = parseValue(value, u.repeat_decay) && u.repeat_decay > 0.0 && u.repeat_decay <= 1.0;
    }
    else if (key == "ig_counts_unknown") ok = parseValue(value, u.ig_counts_unknown);
    // ---- time-budget extensions (hesfm/helix_utility.h, helix_planner.h) ----
    else if (key == "view_aware") ok = parseValue(value, u.view_aware);
    else if (key == "view_decay") {
        ok = parseValue(value, u.view_decay) && u.view_decay > 0.0 && u.view_decay <= 1.0;
    }
    else if (key == "path_frame_spacing") {
        ok = parseValue(value, u.path_frame_spacing) && u.path_frame_spacing >= 0.0;
    }
    else if (key == "path_frame_period") {
        ok = parseValue(value, u.path_frame_period) && u.path_frame_period >= 0.0;
    }
    else if (key == "union_cell") ok = parseValue(value, u.union_cell) && u.union_cell > 0.0;
    else if (key == "clock_overhead") {
        ok = parseValue(value, u.clock_overhead) && u.clock_overhead >= 0.0;
    }
    else if (key == "clock_speed") ok = parseValue(value, u.clock_speed);
    else if (key == "clock_yaw_rate") ok = parseValue(value, u.clock_yaw_rate);
    else if (key == "rate_utility") ok = parseValue(value, p.rate_utility);
    else if (key == "enable_lattice") ok = parseValue(value, p.enable_lattice);
    else if (key == "lattice_random") ok = parseValue(value, p.lattice_random);
    else if (key == "lattice_sample") {
        ok = parseValue(value, p.lattice_sample) && p.lattice_sample >= 0;
    }
    else if (key == "lattice_frontier_views") ok = parseValue(value, p.lattice_frontier_views);
    else if (key == "lattice_novelty") {
        ok = parseValue(value, p.lattice_novelty) && p.lattice_novelty >= 0.0;
    }
    else if (key == "search_beta_low") {
        ok = parseValue(value, p.search_beta_low) && p.search_beta_low >= 0.0;
    }
    else if (key == "search_beta_hide") {
        ok = parseValue(value, p.search_beta_hide) && p.search_beta_hide >= 0.0;
    }
    else if (key == "search_z_low") ok = parseValue(value, p.search_z_low);
    else if (key == "search_radius") {
        ok = parseValue(value, p.search_radius) && p.search_radius >= 0.0;
    }
    else if (key == "search_cell") ok = parseValue(value, p.search_cell) && p.search_cell > 0.0;
    else if (key == "search_min_confidence") {
        ok = parseValue(value, p.search_min_confidence) && p.search_min_confidence >= 0.0 &&
             p.search_min_confidence <= 1.0;
    }
    else if (key == "search_classes") {
        // sun37 ids separated by ':', e.g. 3:6:13
        std::vector<int> classes;
        std::stringstream ss(value);
        std::string item;
        ok = !value.empty();
        while (ok && std::getline(ss, item, ':')) {
            int c = -1;
            ok = parseValue(item, c) && c >= 0 && c < 256;
            classes.push_back(c);
        }
        if (ok) p.search_classes = classes;
    }
    else if (key == "lattice_hit_weight") {
        ok = parseValue(value, p.lattice_hit_weight) && p.lattice_hit_weight >= 0.0;
    }
    else if (key == "lattice_spacing") {
        ok = parseValue(value, p.lattice_spacing) && p.lattice_spacing > 0.0;
    }
    else if (key == "lattice_yaws") ok = parseValue(value, p.lattice_yaws) && p.lattice_yaws >= 1;
    else if (key == "lattice_refine") {
        ok = parseValue(value, p.lattice_refine) && p.lattice_refine >= 1;
    }
    else if (key == "lattice_cache") ok = parseValue(value, p.lattice_cache);
    else if (key == "lattice_cache_check") ok = parseValue(value, p.lattice_cache_check);
    else if (key == "lattice_free_mask") ok = parseValue(value, p.lattice_free_mask);
    else if (key == "unknown_decay") {
        ok = parseValue(value, p.unknown_decay) && p.unknown_decay > 0.0 && p.unknown_decay <= 1.0;
    }
    else if (key == "unknown_memory_cell") {
        ok = parseValue(value, p.unknown_memory_cell) && p.unknown_memory_cell > 0.0;
    }
    else if (key == "vacuity_min") ok = parseValue(value, u.vacuity_min);
    else if (key == "max_distance") ok = parseValue(value, u.max_distance);
    else if (key == "lambda_yaw") ok = parseValue(value, u.lambda_yaw);
    else if (key == "lambda_alt") ok = parseValue(value, u.lambda_alt);
    else if (key == "max_altitude_change") ok = parseValue(value, u.max_altitude_change);
    else if (key == "clearance_radius") ok = parseValue(value, u.clearance_radius);
    else if (key == "robot_radius") ok = parseValue(value, u.robot_radius);
    else if (key == "unknown_risk") ok = parseValue(value, u.unknown_risk);
    else if (key == "lethal_cost") {
        int cost = 0;
        ok = parseValue(value, cost);
        if (ok) {
            u.lethal_cost = static_cast<int8_t>(std::min(std::max(cost, 0), 100));
        }
    }
    else if (key == "body_collision") {
        std::string mode;
        ok = parseValue(value, mode);
        std::transform(mode.begin(), mode.end(), mode.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (ok && mode == "any_cell") {
            u.body_collision = hesfm::HelixBodyCollision::ANY_CELL;
        } else if (ok && mode == "lethal_only") {
            u.body_collision = hesfm::HelixBodyCollision::LETHAL_ONLY;
        } else {
            ok = false;
        }
    }
    else if (key == "allow_unknown_viewpoint") ok = parseValue(value, u.allow_unknown_viewpoint);
    else {
        known = false;
    }
    if (!known || !ok) {
        if (error != nullptr) {
            *error = known ? "bad value for planner key " + key + ": " + value
                           : "unknown planner key " + key;
        }
        return false;
    }
    return true;
}

bool loadHelixPolicyConfig(const SimConfig& config, const std::string& method_name,
                           HelixPolicyConfig& out, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    out = HelixPolicyConfig();
    if (!findHelixMethod(method_name, out.method)) {
        return fail("unknown HELIX method " + method_name);
    }
    std::string err;

    // 1. The parameter file of the live node.
    if (!config.helix_params_path.empty()) {
        std::ifstream in(config.helix_params_path);
        if (!in) {
            return fail("cannot read " + config.helix_params_path);
        }
        std::ostringstream text;
        text << in.rdbuf();
        try {
            const YAML::Node root = YAML::Load(text.str());
            if (!root.IsMap()) {
                return fail(config.helix_params_path + ": not a map");
            }
            for (const auto& kv : root) {
                YAML::Emitter value;
                value.SetSeqFormat(YAML::Flow);
                value.SetMapFormat(YAML::Flow);
                value << kv.second;
                if (!applyHelixKey(out, kv.first.as<std::string>(), value.c_str(), &err)) {
                    return fail(config.helix_params_path + ": " + err);
                }
            }
        } catch (const YAML::Exception& e) {
            return fail(config.helix_params_path + ": " + e.what());
        }
    }

    // 2. Protocol-forced keys, then the target memory of the simulator: one
    //    pair of values for every method that plans on frontier clusters.
    KeyValueList forced = config.helix_forced;
    char radius[32];
    std::snprintf(radius, sizeof(radius), "%.10g", config.target_memory_radius);
    forced.emplace_back("target_memory_radius", radius);
    forced.emplace_back("target_max_attempts", std::to_string(config.target_memory_max_attempts));
    for (const auto& kv : forced) {
        if (!applyHelixKey(out, kv.first, kv.second, &err)) {
            return fail("helix.forced: " + err);
        }
        out.applied.emplace_back(kv.first, kv.second);
    }

    // 3. Command-line overrides. The method owns the tier switches.
    static const std::set<std::string> method_keys = {"enable_p1", "enable_p2", "enable_p3",
                                                      "enable_p4"};
    for (const auto& kv : config.helix_overrides) {
        if (method_keys.count(kv.first) > 0) {
            return fail("helix." + kv.first + " is set by the method name (--policy)");
        }
        if (!applyHelixKey(out, kv.first, kv.second, &err)) {
            return fail("--set helix: " + err);
        }
        out.applied.emplace_back(kv.first, kv.second);
    }

    // 4. The method.
    out.planner.enable_p1 = out.method.p1;
    out.planner.enable_p2 = out.method.p2;
    out.planner.enable_p3 = out.method.p3;
    out.planner.enable_p4 = out.method.p4;
    if (!(out.map_resolution > 0.0)) {
        return fail("helix.map_resolution must be positive");
    }
    return true;
}

std::string helixPlannerConfigJson(const HelixPolicyConfig& config) {
    const hesfm::HelixPlannerConfig& p = config.planner;
    const hesfm::HelixUtilityConfig& u = p.utility;
    std::ostringstream o;
    o << "{\"enable\": [" << (p.enable_p1 ? "true" : "false") << ", "
      << (p.enable_p2 ? "true" : "false") << ", " << (p.enable_p3 ? "true" : "false") << ", "
      << (p.enable_p4 ? "true" : "false") << "]"
      << ", \"map_resolution\": " << fixed(config.map_resolution, 4)
      << ", \"max_goals\": " << p.max_goals << ", \"risk_gate\": " << fixed(p.risk_gate, 4)
      << ", \"min_goal_dist\": " << fixed(p.min_goal_dist, 3)
      << ", \"min_goal_yaw\": " << fixed(p.min_goal_yaw, 6)
      << ",\n      \"weights\": {\"ig\": " << fixed(u.weights.w_ig, 4)
      << ", \"sn\": " << fixed(u.weights.w_sn, 4) << ", \"tr\": " << fixed(u.weights.w_tr, 4)
      << ", \"ur\": " << fixed(u.weights.w_ur, 4) << ", \"mc\": " << fixed(u.weights.w_mc, 4)
      << ", \"risk\": " << fixed(u.weights.w_risk, 4) << ", \"c3d\": " << fixed(u.weights.w_3d, 4)
      << "}"
      << ",\n      \"sensor\": {\"range\": " << fixed(u.sensor.range, 3)
      << ", \"fov_h\": " << fixed(u.sensor.fov_h, 6) << ", \"fov_v\": " << fixed(u.sensor.fov_v, 6)
      << ", \"num_rays\": " << u.sensor.num_rays
      << ", \"mount_pitch_down\": " << fixed(u.sensor.mount_pitch_down, 6) << "}"
      << ",\n      \"obs_decay\": " << fixed(u.obs_decay, 4)
      << ", \"vacuity_min\": " << fixed(u.vacuity_min, 4)
      << ", \"repeat_decay\": " << fixed(u.repeat_decay, 6)
      << ", \"ig_counts_unknown\": " << (u.ig_counts_unknown ? "true" : "false")
      << ", \"view_aware\": " << (u.view_aware ? "true" : "false")
      << ", \"view_decay\": " << fixed(u.view_decay, 6)
      << ", \"path_frame_spacing\": " << fixed(u.path_frame_spacing, 3)
      << ", \"path_frame_period\": " << fixed(u.path_frame_period, 3)
      << ", \"union_cell\": " << fixed(u.union_cell, 3)
      << ", \"clock\": {\"overhead\": " << fixed(u.clock_overhead, 3)
      << ", \"speed\": " << fixed(u.clock_speed, 3)
      << ", \"yaw_rate\": " << fixed(u.clock_yaw_rate, 3) << "}"
      << ", \"rate_utility\": " << (p.rate_utility ? "true" : "false")
      << ", \"lattice\": {\"enabled\": " << (p.enable_lattice ? "true" : "false")
      << ", \"spacing\": " << fixed(p.lattice_spacing, 3)
      << ", \"yaws\": " << p.lattice_yaws << ", \"refine\": " << p.lattice_refine
      << ", \"random\": " << (p.lattice_random ? "true" : "false")
      << ", \"sample\": " << p.lattice_sample
      << ", \"frontier_views\": " << (p.lattice_frontier_views ? "true" : "false")
      << ", \"hit_weight\": " << fixed(p.lattice_hit_weight, 4)
      << ", \"novelty\": " << fixed(p.lattice_novelty, 4) << "}"
      << ", \"unknown_decay\": " << fixed(p.unknown_decay, 6)
      << ", \"unknown_memory_cell\": " << fixed(p.unknown_memory_cell, 3)
      << ", \"search\": {\"beta_low\": " << fixed(p.search_beta_low, 4)
      << ", \"beta_hide\": " << fixed(p.search_beta_hide, 4)
      << ", \"z_low\": " << fixed(p.search_z_low, 3) << ", \"radius\": " << fixed(p.search_radius, 3)
      << ", \"cell\": " << fixed(p.search_cell, 3)
      << ", \"min_confidence\": " << fixed(p.search_min_confidence, 3) << ", \"classes\": ["
      << [&p] {
             std::string s;
             for (size_t i = 0; i < p.search_classes.size(); ++i) {
                 s += (i ? ", " : "") + std::to_string(p.search_classes[i]);
             }
             return s;
         }()
      << "]}"
      << ", \"max_distance\": " << fixed(u.max_distance, 3)
      << ", \"lambda_yaw\": " << fixed(u.lambda_yaw, 4)
      << ", \"clearance_radius\": " << fixed(u.clearance_radius, 3)
      << ", \"robot_radius\": " << fixed(u.robot_radius, 3)
      << ", \"unknown_risk\": " << fixed(u.unknown_risk, 3)
      << ", \"lethal_cost\": " << static_cast<int>(u.lethal_cost)
      << ", \"body_collision\": \""
      << (u.body_collision == hesfm::HelixBodyCollision::ANY_CELL ? "any_cell" : "lethal_only")
      << "\", \"allow_unknown_viewpoint\": " << (u.allow_unknown_viewpoint ? "true" : "false")
      << ",\n      \"task_relevance\": " << listJson(u.task_relevance, 3)
      << ",\n      \"tau_lc\": " << fixed(p.tau_lc, 4)
      << ", \"lc_standoff\": " << fixed(p.lc_standoff, 3)
      << ", \"lc_cooldown\": " << fixed(p.lc_cooldown, 3)
      << ", \"lc_reach_dist\": " << fixed(p.lc_reach_dist, 3)
      << ", \"lc_reach_yaw\": " << fixed(p.lc_reach_yaw, 6)
      << ", \"lc_timeout\": " << fixed(p.lc_timeout, 3)
      << ", \"tau_obs\": " << fixed(p.tau_obs, 4)
      << ", \"reobs_standoff\": " << fixed(p.reobs_standoff, 3)
      << ", \"num_ring_viewpoints\": " << p.num_ring_viewpoints
      << ",\n      \"tau_vacuity\": " << fixed(p.tau_vacuity, 4)
      << ", \"coarse_factor\": " << p.coarse_factor
      << ", \"cluster_radius\": " << fixed(p.cluster_radius, 3)
      << ", \"min_cluster_size\": " << p.min_cluster_size
      << ", \"max_clusters\": " << p.max_clusters
      << ", \"frontier_z_below\": " << fixed(p.frontier_z_below, 3)
      << ", \"frontier_z_above\": " << fixed(p.frontier_z_above, 3)
      << ", \"frontier_cluster_radius\": " << fixed(p.frontier_cluster_radius, 3)
      << ", \"min_frontier_cluster\": " << p.min_frontier_cluster
      << ", \"frontier_standoff_factors\": " << listJson(p.frontier_standoff_factors, 4)
      << ", \"frontier_standoff_factor\": " << fixed(p.frontier_standoff_factor, 4)
      << ", \"target_memory_radius\": " << fixed(p.target_memory_radius, 3)
      << ", \"target_max_attempts\": " << p.target_max_attempts
      << ",\n      \"bonus\": {\"loop_closure\": " << fixed(p.bonus_lc, 4)
      << ", \"object_reobservation\": " << fixed(p.bonus_reobs, 4)
      << ", \"semantic_uncertainty\": " << fixed(p.bonus_vacuity, 4)
      << ", \"frontier\": " << fixed(p.bonus_frontier, 4) << "}"
      << ", \"dedup_dist\": " << fixed(p.dedup_dist, 3)
      << ", \"dedup_yaw\": " << fixed(p.dedup_yaw, 6)
      << ",\n      \"applied\": [";
    for (std::size_t i = 0; i < config.applied.size(); ++i) {
        o << (i ? ", " : "")
          << jsonString(config.applied[i].first + "=" + config.applied[i].second);
    }
    o << "]}";
    return o.str();
}

TargetOutcome targetOutcome(const std::string& examined) {
    if (examined.empty() || examined == rejectReasonName(RejectReason::STALL)) {
        return TargetOutcome::ATTEMPT;
    }
    if (examined == rejectReasonName(RejectReason::NOT_NAVIGABLE)) {
        return TargetOutcome::REFUSED;
    }
    return TargetOutcome::NONE;
}

std::string targetMemoryJson(const hesfm::HelixTargetMemory& memory) {
    std::ostringstream o;
    o << "{\"targets\": " << memory.size() << ", \"blocked\": " << memory.numBlocked() << "}";
    return o.str();
}

std::string targetMemoryResultJson(const hesfm::HelixTargetMemory& memory,
                                   long long blocked_clusters) {
    std::ostringstream o;
    o << "{\"radius\": " << fixed(memory.radius(), 3)
      << ", \"max_attempts\": " << memory.maxAttempts()
      << ", \"targets\": " << memory.size() << ", \"blocked\": " << memory.numBlocked()
      << ", \"blocked_clusters\": " << blocked_clusters << "}";
    return o.str();
}

bool parseGoalRule(const std::string& text, hesfm::HelixUsablePlannerConfig& config,
                   std::string& error) {
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ';')) {
        if (item.empty()) {
            continue;
        }
        const std::size_t at = item.find('=');
        const std::string key = item.substr(0, at);
        const std::string value = at == std::string::npos ? "" : item.substr(at + 1);
        if (key == "rule") {
            if (!hesfm::helixGoalRuleFromName(value, config.rule)) {
                error = "--goal-rule: unknown rule \"" + value + "\"";
                return false;
            }
            continue;
        }
        char* end = nullptr;
        const double number = std::strtod(value.c_str(), &end);
        if (value.empty() || *end != '\0' || !std::isfinite(number) || number < 0.0) {
            error = "--goal-rule wants key=number[;key=number], got \"" + item + "\"";
            return false;
        }
        if (key == "tolerance") config.tolerance = number;
        else if (key == "max_deviation") config.max_deviation = number;
        else if (key == "trace_factor") config.trace_factor = number;
        else if (key == "priority") config.priority = number;
        else if (key == "max_views") config.max_views = static_cast<int>(number);
        else if (key == "judged") config.judged = static_cast<int>(number);
        else if (key == "revisit_spacing") config.revisit_spacing = number;
        else if (key == "path_margin") config.path_margin = number;
        else if (key == "min_overlap") config.min_overlap = number;
        else if (key == "q_xy") config.q_xy = number;
        else if (key == "q_turn") config.q_turn = number;
        else if (key == "q_psi") config.q_psi = number;
        else if (key == "revisit") config.revisit = number != 0.0;
        else if (key == "path_loops") config.path_loops = number != 0.0;
        else if (key == "side_view") config.side_view = number != 0.0;
        else if (key == "glance") config.glance = number != 0.0;
        else if (key == "glance_all") config.glance_all = number != 0.0;
        else if (key == "may_fail") config.may_fail = number != 0.0;
        else if (key == "twice") config.twice = number != 0.0;
        else if (key == "same_clock") config.same_clock = number != 0.0;
        else if (key == "detour") config.detour = number != 0.0;
        else if (key == "rerank") config.rerank = number != 0.0;
        else if (key == "offers") config.offers = number != 0.0;
        else if (key == "restore") config.restore = number != 0.0;
        else if (key == "steady_rate") config.steady_rate = number != 0.0;
        else if (key == "own_loops") config.own_loops = number != 0.0;
        else if (key == "whole_map") config.whole_map = number != 0.0;
        else if (key == "fit_passes") config.fit_passes = static_cast<int>(number);
        else if (key == "schedule") config.schedule = number != 0.0;
        else if (key == "interval") config.interval = number;
        else if (key == "max_delay") config.max_delay = number;
        else if (key == "decline") config.decline = std::min(number, 1.0);
        else if (key == "look_share") config.look_share = number;
        else if (key == "offer_stay") config.offer_stay = number;
        else if (key == "offer_rise") config.offer_rise = number != 0.0;
        else if (key == "offer_effect") config.offer_effect = number != 0.0;
        else if (key == "gaps") config.gaps = number != 0.0;
        else if (key == "explore_rate") config.explore_rate = number != 0.0;
        else if (key == "wears_off") config.wears_off = number != 0.0;
        else if (key == "wear_start") config.wear_start = number;
        else if (key == "loops_wear") config.loops_wear = number != 0.0;
        else if (key == "bring_back") config.bring_back = number != 0.0;
        else if (key == "usable_only") config.usable_only = number != 0.0;
        else if (key == "balance") config.balance = static_cast<int>(number);
        else if (key == "know_time") config.know_time = number != 0.0;
        else if (key == "followers") config.followers = static_cast<int>(number);
        else if (key == "loop_weight") config.loop_weight = number;
        else {
            error = "--goal-rule: unknown key \"" + key + "\"";
            return false;
        }
    }
    return true;
}

hesfm::HelixMapView entropySignalView(const hesfm::HelixMapView& map) {
    std::vector<std::pair<hesfm::HelixMapView::Key, hesfm::HelixCell>> cells(map.cells().begin(),
                                                                             map.cells().end());
    std::sort(cells.begin(), cells.end(),
              [](const std::pair<hesfm::HelixMapView::Key, hesfm::HelixCell>& a,
                 const std::pair<hesfm::HelixMapView::Key, hesfm::HelixCell>& b) {
                  return a.first < b.first;
              });
    hesfm::HelixMapView out(map.resolution());
    for (auto& entry : cells) {
        entry.second.vacuity = entry.second.entropy;
        out.upsert(map.centerOf(entry.first), entry.second);
    }
    out.finalize();
    return out;
}

// =============================================================================
// Policy
// =============================================================================

HelixPolicy::HelixPolicy(const HelixPolicyConfig& config)
    : config_(config), planner_(config.planner) {}

std::vector<Goal> HelixPolicy::plan(const PolicyInput& input) {
    stats_ = hesfm::HelixPlanStats();
    candidates_.clear();
    landmarks_given_ = 0;
    used_free_space_ = false;
    executed_ = -1;
    ++cycles_;
    std::vector<Goal> goals;
    if (input.map == nullptr) {
        return goals;
    }

    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    const hesfm::HelixOccupancy* occupancy = nullptr;
    if (layers != nullptr && config_.method.free_space && config_.use_occupancy) {
        occupancy = layers->occupancy;
    }
    static const hesfm::HelixLandmarkList no_landmarks;
    const hesfm::HelixLandmarkList& landmarks =
        (layers != nullptr && config_.method.landmarks) ? layers->landmarks : no_landmarks;
    landmarks_given_ = static_cast<int>(landmarks.size());
    landmarks_given_total_ += landmarks_given_;
    used_free_space_ = occupancy != nullptr;

    // Robot pose at the flight height; the candidates inherit its altitude.
    const Eigen::Isometry3d robot =
        makeBodyPose(input.pose.x, input.pose.y, input.pose.z, input.pose.yaw);

    if (config_.planner.lattice_cache) {
        // What the frames since the previous plan changed: the lattice cache
        // recomputes what they may reach. Unknown changes drop the cache, and
        // so does a free-space layer that carves farther than the frames'
        // range (a footprint of that range would not hold its changes).
        const bool carves_beyond = layers != nullptr && layers->occupancy != nullptr &&
                                   input.changes != nullptr &&
                                   layers->free_space_max_range > input.changes->range_max;
        if (input.changes != nullptr && input.changes->complete && !carves_beyond) {
            hesfm::HelixMapChanges changes;
            changes.frames.reserve(input.changes->frames.size());
            for (const MapChanges::Frame& f : input.changes->frames) {
                hesfm::HelixMapChanges::Frame frame;
                frame.origin = f.origin;
                for (std::size_t k = 0; k < 4; ++k) {
                    frame.corners[k] = f.sensor_rotation * input.changes->corner_rays[k];
                }
                frame.range = input.changes->range_max;
                changes.frames.push_back(frame);
            }
            changes.map_cells = input.changes->map_cells;
            planner_.noteMapChanges(changes);
        } else {
            planner_.markAllMapChanged();
        }
    }
    if ((config_.planner.lattice_random || config_.planner.lattice_sample > 0) &&
        input.rng != nullptr) {
        // The random baselines draw one value per plan from the episode's
        // policy stream.
        planner_.setLatticeSeed(input.rng->next());
    }
    if (config_.method.entropy_signal) {
        const hesfm::HelixMapView view = entropySignalView(*input.map);
        candidates_ = planner_.plan(view, occupancy, robot, landmarks, input.sim_time, &stats_);
        if (rule_ != nullptr && occupancy != nullptr) {
            applyGoalRule(input, view, *occupancy);
        }
    } else {
        candidates_ =
            planner_.plan(*input.map, occupancy, robot, landmarks, input.sim_time, &stats_);
        if (rule_ != nullptr && occupancy != nullptr) {
            applyGoalRule(input, *input.map, *occupancy);
        }
    }

    goals.reserve(candidates_.size());
    for (const hesfm::HelixCandidate& c : candidates_) {
        Goal g;
        g.x = c.pose.translation().x();
        g.y = c.pose.translation().y();
        g.z = c.pose.translation().z();
        g.yaw = yawOf(c.pose);
        g.type = helixGoalTypeName(c.type);
        g.score = c.score;
        if (rule_ != nullptr && goals.size() < ranked_.size()) {
            g.glance_time = ranked_[goals.size()].glance_time;
            g.glance_yaw = ranked_[goals.size()].glance_yaw;
        }
        goals.push_back(g);
    }

    // ---- totals ----
    for (int i = 0; i < hesfm::kHelixNumGoalTypes; ++i) {
        const hesfm::HelixTierStats& t = stats_.tiers[static_cast<std::size_t>(i)];
        hesfm::HelixTierStats& sum = totals_[static_cast<std::size_t>(i)];
        sum.generated += t.generated;
        sum.valid += t.valid;
        sum.rejected_invalid += t.rejected_invalid;
        sum.rejected_risk += t.rejected_risk;
        sum.rejected_nonfinite += t.rejected_nonfinite;
        sum.rejected_at_robot += t.rejected_at_robot;
        sum.proposed += t.proposed;
        sum.rejected_duplicate += t.rejected_duplicate;
        sum.returned += t.returned;
    }
    cycles_with_lc_active_ += stats_.lc_active_landmark_id >= 0 ? 1 : 0;
    lc_activations_ += stats_.lc_activated ? 1 : 0;
    ++lc_endings_[static_cast<std::size_t>(stats_.lc_ended)];
    blocked_vacuity_total_ += static_cast<long long>(stats_.num_vacuity_clusters_blocked);
    blocked_frontier_total_ += static_cast<long long>(stats_.num_frontier_clusters_blocked);
    return goals;
}

void HelixPolicy::setGoalRule(const hesfm::HelixUsablePlannerConfig& rule,
                              const LocalizationLayer& localization, double mission_time) {
    rule_ = std::make_unique<hesfm::HelixUsablePlanner>(rule);
    localization_ = &localization;
    mission_time_ = mission_time;
    // The rule wants every refined goal, and the first pass for its revisits.
    config_.planner.lattice_keep_first_pass = true;
    config_.planner.max_goals = config_.planner.lattice_refine;
    planner_ = hesfm::HelixPlanner(config_.planner);
}

void HelixPolicy::askHost(const PolicyInput& input) {
    host_goals_ = host_->plan(input);
    candidates_.clear();
    host_index_.clear();
    for (const Goal& g : host_goals_) {
        hesfm::HelixCandidate c;
        c.pose = makeBodyPose(g.x, g.y, input.pose.z, g.yaw);
        c.type = hesfm::HelixGoalType::FRONTIER;
        c.target = c.pose.translation();
        c.score = g.score;
        host_index_.push_back(static_cast<int>(candidates_.size()));
        candidates_.push_back(std::move(c));
    }
}

int HelixPolicy::nextOfHost(const PolicyInput& input) const {
    // The executor refuses a goal where the robot already is and flies the next one of the list.
    const ExecutorConfig executor;
    for (std::size_t i = 0; i < host_goals_.size(); ++i) {
        const Goal& g = host_goals_[i];
        if (std::hypot(g.x - input.pose.x, g.y - input.pose.y) >= executor.min_move ||
            std::fabs(wrapAngle(g.yaw - input.pose.yaw)) >= executor.min_turn_deg * M_PI / 180.0) {
            return static_cast<int>(i);
        }
    }
    return 0;
}

void HelixPolicy::tellHost(const CycleFeedback& feedback) {
    // What happened to its goals, in its order. A look aside on the way to a
    // goal and the goal itself are the same to it, a revisit is none of its goals.
    CycleFeedback own = feedback;
    own.num_goals = static_cast<int>(host_goals_.size());
    own.executed = -1;
    own.examined.clear();
    for (std::size_t i = 0; i < feedback.examined.size() && i < host_index_.size(); ++i) {
        if (const int h = host_index_[i]; h >= 0) {
            // The ones before it were left out as places where the robot already is.
            own.examined.resize(std::max<std::size_t>(own.examined.size(), static_cast<std::size_t>(h) + 1),
                                rejectReasonName(RejectReason::STALL));
            own.examined[static_cast<std::size_t>(h)] = feedback.examined[i];
            own.executed = feedback.executed == static_cast<int>(i) ? h : own.executed;
        }
    }
    host_->onCycle(own);
}

void HelixPolicy::applyGoalRule(const PolicyInput& input, const hesfm::HelixMapView& map,
                                const hesfm::HelixOccupancy& occupancy) {
    using hesfm::HelixMotionGoal;
    if (host_ != nullptr) {
        askHost(input);
    }
    const std::vector<LocalizationLayer::Keyframe>& keyframes = localization_->keyframes();
    if (estimated_ != nullptr && estimated_->builds() != builds_) {
        builds_ = estimated_->builds();
        rule_->clearSurface();
    }
    for (std::size_t k = static_cast<std::size_t>(rule_->surface().size()); k < keyframes.size(); ++k) {
        rule_->addKeyframe(estimated_ != nullptr ? estimated_->pose(static_cast<int>(k)) : keyframes[k].pose,
                           keyframes[k].z, keyframes[k].path, keyframes[k].surfels);
    }
    const auto goalOf = [](const hesfm::HelixCandidate& c) {
        HelixMotionGoal g;
        g.pose = hesfm::HelixPlanarPose(c.pose.translation().x(), c.pose.translation().y(), yawOf(c.pose));
        g.gain = std::max(0.0, c.terms.total);
        return g;
    };
    std::vector<HelixMotionGoal> explorer;
    const int next = host_ != nullptr ? nextOfHost(input) : -1;
    for (std::size_t i = 0; i < candidates_.size(); ++i) {
        if (host_ != nullptr && static_cast<int>(i) != next) {
            continue;
        }
        explorer.push_back(goalOf(candidates_[i]));
        explorer.back().source = static_cast<int>(i);
        explorer.back().gain = host_ != nullptr ? -1.0 : explorer.back().gain;
    }
    std::vector<HelixMotionGoal> views;
    if (rule_->config().rule != hesfm::HelixGoalRule::PASSIVE) {
        // The lattice, thinned to the spacing of the revisit goals, and the
        // turns on the spot.
        const int step = std::max(1, static_cast<int>(std::lround(rule_->config().revisit_spacing /
                                                                  occupancy.resolution())));
        for (const hesfm::HelixCandidate& c : planner_.latticeFirstPass()) {
            const hesfm::HelixOccupancy::Key key = occupancy.keyOf(c.pose.translation());
            const bool here = std::hypot(c.pose.translation().x() - input.pose.x,
                                         c.pose.translation().y() - input.pose.y) < 0.05;
            if (here || (key.x % step == 0 && key.y % step == 0)) {
                views.push_back(goalOf(c));
            }
        }
    }
    const hesfm::HelixPlanarPose robot(input.pose.x, input.pose.y, input.pose.yaw);
    const double now = input.sim_time;
    hesfm::HelixFreeMask mask;
    mask.build(map, occupancy);
    const auto posesOf = [&](const std::vector<hesfm::HelixPlanarPose>& frames) {
        std::vector<Eigen::Isometry3d> poses;
        for (const hesfm::HelixPlanarPose& f : frames) {
            poses.push_back(makeBodyPose(f.x, f.y, input.pose.z, f.yaw));
        }
        return poses;
    };
    ranked_ = rule_->rank(localization_->backend(), occupancy, robot, input.pose.z, explorer, views, &rule_stats_,
                          std::max(0.0, mission_time_ - now), now - localization_->time(),
                          [&](const std::vector<hesfm::HelixPlanarPose>& frames) {
                              return planner_.framesGain(map, &occupancy, posesOf(frames), mask.empty() ? nullptr : &mask);
                          });
    if (explain_ != nullptr) {
        *explain_ << "{\"time\": " << fixed(now, 3) << ", \"robot\": [" << fixed(robot.x, 4) << ", "
                  << fixed(robot.y, 4) << ", " << fixed(robot.yaw, 5) << "], \"decision\": " << rule_->explainJson(ranked_)
                  << "}\n";
    }
    if (host_ != nullptr) {
        // First what is flown instead of its own goal, then all its goals in its order.
        std::vector<HelixMotionGoal> list;
        if (!ranked_.empty() && (ranked_.front().source < 0 || ranked_.front().glance_time >= 0.0)) {
            list.push_back(ranked_.front());
        }
        const auto own = std::find_if(ranked_.begin(), ranked_.end(), [&](const HelixMotionGoal& g) {
            return g.source == next && g.glance_time < 0.0;
        });
        for (std::size_t i = 0; i < candidates_.size(); ++i) {
            list.push_back(static_cast<int>(i) == next && own != ranked_.end() ? *own : goalOf(candidates_[i]));
            list.back().source = static_cast<int>(i);
        }
        ranked_ = std::move(list);
        host_index_.clear();
        for (const HelixMotionGoal& g : ranked_) {
            host_index_.push_back(g.source);
        }
    }
    std::vector<hesfm::HelixCandidate> goals;
    goals.reserve(ranked_.size());
    for (const HelixMotionGoal& g : ranked_) {
        if (g.source >= 0) {
            goals.push_back(candidates_[static_cast<std::size_t>(g.source)]);
            if (g.glance_time >= 0.0) {
                goals.back().path_poses = posesOf(g.frames);
            }
        } else {
            hesfm::HelixCandidate c;
            c.pose = makeBodyPose(g.pose.x, g.pose.y, input.pose.z, g.pose.yaw);
            c.type = hesfm::HelixGoalType::LOOP_CLOSURE;
            c.target = c.pose.translation();
            c.lattice = true;
            c.terms.total = g.gain;
            c.terms.time = g.time;
            c.path_poses = posesOf(g.frames);
            goals.push_back(std::move(c));
        }
        goals.back().score = g.score;
    }
    candidates_.swap(goals);
}

void HelixPolicy::onCycle(const CycleFeedback& feedback) {
    executed_ = feedback.executed;
    if (rule_ != nullptr && executed_ >= 0 && executed_ < static_cast<int>(ranked_.size())) {
        const hesfm::HelixMotionGoal& g = ranked_[static_cast<std::size_t>(executed_)];
        rule_->noteFlown(g);
        revisits_ += g.source < 0 ? 1 : 0;
        glances_ += g.glance_time >= 0.0 ? 1 : 0;
        revisit_time_ += g.source < 0 ? g.time : 0.0;
    }
    if (executed_ >= 0 && executed_ < static_cast<int>(candidates_.size())) {
        ++executed_by_type_[static_cast<std::size_t>(
            candidates_[static_cast<std::size_t>(executed_)].type)];
    }
    if (host_ != nullptr) {
        tellHost(feedback);
        return;
    }
    // Target memory: the two rules every frontier consumer follows.
    for (std::size_t i = 0; i < feedback.examined.size() && i < candidates_.size(); ++i) {
        switch (targetOutcome(feedback.examined[i])) {
            case TargetOutcome::ATTEMPT:
                planner_.noteGoalAttempt(candidates_[i]);
                break;
            case TargetOutcome::REFUSED:
                planner_.blockGoalTarget(candidates_[i]);
                break;
            case TargetOutcome::NONE:
                break;
        }
    }
}

std::string HelixPolicy::cycleJson() const {
    std::ostringstream o;
    o << "{\"landmarks\": " << landmarks_given_
      << ", \"free_space\": " << (used_free_space_ ? "true" : "false")
      << ", \"lc_active\": " << (stats_.lc_active_landmark_id >= 0 ? "true" : "false")
      << ", \"lc_active_landmark\": " << stats_.lc_active_landmark_id
      << ", \"lc_preempted\": " << (stats_.lc_preempted ? "true" : "false")
      << ", \"lc_activated\": " << (stats_.lc_activated ? "true" : "false")
      << ", \"lc_ended\": \"" << lcEndName(stats_.lc_ended) << "\""
      << ", \"frontier_cells\": " << stats_.num_frontier_cells
      << ", \"frontier_clusters\": " << stats_.num_frontier_clusters
      << ", \"legacy_frontiers\": " << (stats_.legacy_frontiers_used ? "true" : "false")
      << ", \"vacuity_seeds\": " << stats_.num_high_vacuity_cells
      << ", \"vacuity_clusters\": " << stats_.num_vacuity_clusters
      << ", \"mean_cell_vacuity\": " << fixed(stats_.mean_cell_vacuity, 6)
      << ", \"lattice\": {\"used\": " << (stats_.lattice_used ? "true" : "false")
      << ", \"positions\": " << stats_.num_lattice_positions
      << ", \"blocked\": " << stats_.num_lattice_blocked
      << ", \"refined\": " << stats_.num_lattice_refined
      << ", \"unknown_regions\": " << planner_.unknownMemory().size() << "}"
      << ", \"blocked_clusters\": {\"semantic_uncertainty\": "
      << stats_.num_vacuity_clusters_blocked << ", \"frontier\": "
      << stats_.num_frontier_clusters_blocked << "}"
      << ", \"target_memory\": " << targetMemoryJson(planner_.targetMemory())
      << ", \"tiers\": " << tiersJson(stats_.tiers) << ", \"executed\": ";
    if (executed_ >= 0 && executed_ < static_cast<int>(candidates_.size())) {
        const hesfm::HelixCandidate& c = candidates_[static_cast<std::size_t>(executed_)];
        o << "{\"rank\": " << executed_ << ", \"type\": \"" << helixGoalTypeName(c.type)
          << "\", \"score\": " << fixed(c.score, 6) << ", \"terms\": " << termsJson(c.terms)
          << ", \"target\": [" << fixed(c.target.x(), 4) << ", " << fixed(c.target.y(), 4)
          << ", " << fixed(c.target.z(), 4) << "]"
          << ", \"target_landmark\": " << c.target_landmark_id
          << ", \"target_vacuity\": " << fixed(c.target_vacuity, 6) << "}";
    } else {
        o << "null";
    }
    if (rule_ != nullptr) {
        const hesfm::HelixUsablePlannerStats& s = rule_stats_;
        o << ", \"goal_rule\": {\"explorer_goals\": " << s.explorer_goals
          << ", \"revisit_views\": " << s.revisit_views << ", \"revisit_goals\": " << s.revisit_goals
          << ", \"usable_share\": " << fixed(s.usable_share, 4)
          << ", \"head_deviation\": " << fixed(s.head_deviation, 4)
          << ", \"kappa\": " << fixed(s.kappa, 2) << ", \"success\": " << fixed(s.success, 3)
          << ", \"glance_views\": " << s.glance_views << ", \"glance_goals\": " << s.glance_goals
          << ", \"step_share\": " << fixed(s.step_share, 3)
          << ", \"gain_rate\": " << fixed(s.gain_rate, 4)
          << ", \"trace_drop\": " << fixed(s.trace_drop, 5)
          << ", \"loop_since\": " << fixed(s.loop_since, 1)
          << ", \"loop_offer\": " << fixed(s.loop_offer, 2)
          << ", \"loop_more\": " << fixed(s.loop_more, 2)
          << ", \"gaps\": " << fixed(s.gaps, 1)
          << ", \"wear\": " << fixed(s.wear, 5)
          << ", \"loop_limit\": " << fixed(s.loop_limit, 2)
          << ", \"loop_time\": " << fixed(s.loop_time, 2)
          << ", \"loop_share\": " << fixed(s.loop_share, 4)
          << ", \"loop_due\": " << fixed(s.loop_due, 1)
          << ", \"loop_spacing\": " << fixed(s.loop_spacing, 1)
          << ", \"due\": " << (s.due ? "true" : "false")
          << ", \"units\": " << rule_->surface().units()
          << ", \"came_old\": " << fixed(s.came_old, 1)
          << ", \"gain_all\": " << fixed(s.gain_all, 3) << ", \"rate\": " << fixed(s.rate, 1)
          << ", \"localization\": " << localization_->cycleJson() << ", \"goal\": ";
        if (executed_ >= 0 && executed_ < static_cast<int>(ranked_.size())) {
            const hesfm::HelixMotionGoal& g = ranked_[static_cast<std::size_t>(executed_)];
            o << "{\"revisit\": " << (g.source < 0 ? "true" : "false")
              << ", \"glance\": " << (g.glance_time >= 0.0 ? "true" : "false")
              << ", \"gain\": " << fixed(g.gain, 4) << ", \"length\": " << fixed(g.length, 3)
              << ", \"time\": " << fixed(g.time, 3) << ", \"frames\": " << g.frames.size()
              << ", \"loops\": " << g.loops << ", \"views\": " << g.promised.size()
              << ", \"success\": " << fixed(g.success, 3) << ", \"repaired\": " << fixed(g.repaired, 3)
              << ", \"value_new\": " << fixed(g.value_new, 2)
              << ", \"sure\": " << fixed(g.sure, 4)
              << ", \"value_old\": " << fixed(g.value_old, 2)
              << ", \"value_next\": " << fixed(g.value_next, 2)
              << ", \"time_next\": " << fixed(g.time_next, 3)
              << ", \"surface\": " << fixed(g.surface, 1)
              << ", \"owed\": " << fixed(g.owed, 1) << ", \"missed\": " << fixed(g.missed, 1)
              << ", \"delay\": " << fixed(g.delay, 3) << ", \"loss\": " << fixed(g.loss, 2)
              << ", \"trace_drop\": " << fixed(g.trace_drop, 5)
              << ", \"log_det_drop\": " << fixed(g.log_det_drop, 5)
              << ", \"deviation\": " << fixed(g.deviation, 4) << "}";
        } else {
            o << "null";
        }
        o << "}";
    }
    o << "}";
    return o.str();
}

std::string HelixPolicy::cycleVolatileJson() const {
    std::ostringstream o;
    o << "{\"lattice\": {\"ms_first\": " << fixed(stats_.ms_lattice_first, 3)
      << ", \"ms_second\": " << fixed(stats_.ms_lattice_second, 3)
      << ", \"ms_total\": " << fixed(stats_.ms_total, 3)
      << ", \"ms_mask\": " << fixed(stats_.ms_lattice_mask, 3);
    if (config_.planner.lattice_cache) {
        o << ", \"cache\": {\"cleared\": " << (stats_.lattice_cache_cleared ? "true" : "false")
          << ", \"dirty_cells\": " << stats_.lattice_cache_dirty_cells
          << ", \"positions_reused\": " << stats_.lattice_cache_positions_reused
          << ", \"positions_computed\": " << stats_.lattice_cache_positions_computed
          << ", \"headings_reused\": " << stats_.lattice_cache_headings_reused
          << ", \"headings_computed\": " << stats_.lattice_cache_headings_computed;
        if (config_.planner.lattice_cache_check) {
            o << ", \"checked\": " << stats_.lattice_cache_checked
              << ", \"mismatches\": " << stats_.lattice_cache_mismatches
              << ", \"cells_outside_frames\": " << stats_.lattice_cache_cells_outside_frames;
        }
        o << "}";
    }
    o << "}";
    if (rule_ != nullptr) {
        o << ", \"goal_rule\": {\"ms_covariance\": " << fixed(rule_stats_.ms_covariance, 3)
          << ", \"ms_paths\": " << fixed(rule_stats_.ms_paths, 3)
          << ", \"ms_first\": " << fixed(rule_stats_.ms_first, 3)
          << ", \"ms_second\": " << fixed(rule_stats_.ms_second, 3)
          << ", \"ms_cpu\": " << fixed(rule_stats_.ms_cpu, 3) << "}";
    }
    o << "}";
    return o.str();
}

std::string HelixPolicy::describeJson() const {
    const HelixMethod& m = config_.method;
    std::ostringstream o;
    o << "{\"method\": {\"name\": " << jsonString(m.name)
      << ", \"tiers\": [" << (m.p1 ? "true" : "false") << ", " << (m.p2 ? "true" : "false")
      << ", " << (m.p3 ? "true" : "false") << ", " << (m.p4 ? "true" : "false") << "]"
      << ", \"landmarks\": " << (m.landmarks ? "true" : "false")
      << ", \"free_space\": " << ((m.free_space && config_.use_occupancy) ? "true" : "false")
      << ", \"uncertainty_signal\": \"" << (m.entropy_signal ? "entropy" : "vacuity") << "\"}"
      << ",\n    \"planner\": " << helixPlannerConfigJson(config_)
      << ",\n    \"target_memory\": "
      << targetMemoryResultJson(planner_.targetMemory(),
                                blocked_vacuity_total_ + blocked_frontier_total_)
      << ",\n    \"counters\": {\"cycles\": " << cycles_
      << ", \"cycles_with_lc_active\": " << cycles_with_lc_active_
      << ", \"lc_activations\": " << lc_activations_
      << ", \"lc_ended\": {\"cleared\": " << lc_endings_[1] << ", \"reached\": "
      << lc_endings_[2] << ", \"timeout\": " << lc_endings_[3] << "}"
      << ", \"landmarks_given\": " << landmarks_given_total_
      << ",\n      \"blocked_clusters\": {\"semantic_uncertainty\": " << blocked_vacuity_total_
      << ", \"frontier\": " << blocked_frontier_total_ << "}"
      << ",\n      \"executed_by_tier\": {";
    for (int i = 0; i < hesfm::kHelixNumGoalTypes; ++i) {
        o << (i ? ", " : "") << "\"" << helixGoalTypeName(static_cast<hesfm::HelixGoalType>(i))
          << "\": " << executed_by_type_[static_cast<std::size_t>(i)];
    }
    o << "},\n      \"tiers\": " << tiersJson(totals_) << "}";
    if (rule_ != nullptr) {
        const hesfm::HelixUsablePlannerConfig& r = rule_->config();
        o << ",\n    \"goal_rule\": {\"rule\": \"" << hesfm::helixGoalRuleName(r.rule)
          << "\", \"host\": " << (host_ != nullptr ? "{\"name\": " + jsonString(host_->name()) + ", \"policy\": " + host_->describeJson() + "}" : "null")
          << ", \"tolerance\": " << fixed(r.tolerance, 4) << ", \"q_xy\": " << fixed(r.q_xy, 8)
          << ", \"q_psi\": " << fixed(r.q_psi, 8) << ", \"max_deviation\": " << fixed(r.max_deviation, 4)
          << ", \"trace_factor\": " << fixed(r.trace_factor, 4)
          << ", \"priority\": " << fixed(r.priority, 4) << ", \"max_views\": " << r.max_views
          << ", \"judged\": " << r.judged
          << ", \"revisit_spacing\": " << fixed(r.revisit_spacing, 3)
          << ", \"path_margin\": " << fixed(r.path_margin, 3)
          << ", \"min_overlap\": " << fixed(r.min_overlap, 3)
          << ", \"schedule\": " << (r.schedule ? "true" : "false")
          << ", \"interval\": " << fixed(r.interval, 1)
          << ", \"max_delay\": " << fixed(r.max_delay, 2)
          << ", \"decline\": " << fixed(r.decline, 3)
          << ", \"look_share\": " << fixed(r.look_share, 3)
          << ", \"know_time\": " << (r.know_time ? "true" : "false")
          << ", \"revisit\": " << (r.revisit ? "true" : "false")
          << ", \"path_loops\": " << (r.path_loops ? "true" : "false")
          << ", \"may_fail\": " << (r.may_fail ? "true" : "false")
          << ", \"twice\": " << (r.twice ? "true" : "false")
          << ", \"same_clock\": " << (r.same_clock ? "true" : "false")
          << ", \"detour\": " << (r.detour ? "true" : "false")
          << ", \"rerank\": " << (r.rerank ? "true" : "false")
          << ", \"offers\": " << (r.offers ? "true" : "false")
          << ", \"offer_rise\": " << (r.offer_rise ? "true" : "false")
          << ", \"offer_effect\": " << (r.offer_effect ? "true" : "false")
          << ", \"gaps\": " << (r.gaps ? "true" : "false")
          << ", \"explore_rate\": " << (r.explore_rate ? "true" : "false")
          << ", \"wears_off\": " << (r.wears_off ? "true" : "false")
          << ", \"wear_start\": " << fixed(r.wear_start, 1)
          << ", \"loops_wear\": " << (r.loops_wear ? "true" : "false")
          << ", \"bring_back\": " << (r.bring_back ? "true" : "false")
          << ", \"usable_only\": " << (r.usable_only ? "true" : "false")
          << ", \"balance\": " << r.balance
          << ", \"offer_stay\": " << fixed(r.offer_stay, 2)
          << ", \"restore\": " << (r.restore ? "true" : "false")
          << ", \"steady_rate\": " << (r.steady_rate ? "true" : "false")
          << ", \"own_loops\": " << (r.own_loops ? "true" : "false")
          << ", \"side_view\": " << (r.side_view ? "true" : "false")
          << ", \"glance\": " << (r.glance ? "true" : "false") << ", \"glance_all\": " << (r.glance_all ? "true" : "false")
          << ", \"glances\": " << glances_
          << ", \"whole_map\": " << (r.whole_map ? "true" : "false") << ", \"fit_passes\": " << r.fit_passes
          << ", \"loop_weight\": " << fixed(r.loop_weight, 3)
          << ", \"revisits\": " << revisits_ << ", \"revisit_time\": " << fixed(revisit_time_, 2)
          << ", \"kappa\": " << fixed(rule_->kappa(), 3) << "}";
    }
    o << "}";
    return o.str();
}

std::unique_ptr<Policy> makeHelixPolicy(const std::string& method_name,
                                        const PolicyOptions& options) {
    auto fail = [&](const std::string& message) -> std::unique_ptr<Policy> {
        if (options.error != nullptr) {
            *options.error = message;
        }
        return nullptr;
    };
    if (!options.params.empty()) {
        return fail(method_name + " takes no --policy-set parameter (use --set helix.<key>=...)");
    }
    const SimConfig fallback = defaultSimConfig();
    const SimConfig& sim = options.config != nullptr ? *options.config : fallback;
    HelixPolicyConfig config;
    std::string error;
    if (!loadHelixPolicyConfig(sim, method_name, config, &error)) {
        return fail(error);
    }
    return std::unique_ptr<Policy>(new HelixPolicy(config));
}

}  // namespace helix_sim
