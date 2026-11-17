/**
 * @file sim_config.cpp
 * @brief Protocol configuration of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/sim_config.h"

#include <yaml-cpp/yaml.h>

#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>

namespace helix_sim {

namespace {

bool readFile(const std::string& path, std::string& text) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    text = ss.str();
    return true;
}

std::string directoryOf(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

/// Every key of `node` must be in `known`.
bool checkKeys(const YAML::Node& node, const std::string& section,
               const std::set<std::string>& known, std::string& error) {
    if (!node.IsMap()) {
        error = section + " must be a map";
        return false;
    }
    for (const auto& kv : node) {
        const std::string key = kv.first.as<std::string>();
        if (known.count(key) == 0) {
            error = "unknown key " + section + (section.empty() ? "" : ".") + key;
            return false;
        }
    }
    return true;
}

template <typename T>
void read(const YAML::Node& node, const char* key, T& value) {
    if (node[key]) {
        value = node[key].as<T>();
    }
}

}  // namespace

uint64_t fnv1a64(const std::string& bytes, uint64_t seed) {
    uint64_t h = seed;
    for (unsigned char c : bytes) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::string hex64(uint64_t value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return buf;
}

std::vector<double> protocolTaskRelevance() {
    //      wall floor cabinet bed chair sofa table door window bookshelf
    return {0.2, 0.7, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8, 0.4, 0.5,
            // picture counter blinds desk shelves curtain dresser pillow mirror floor_mat
            0.5, 0.5, 0.5, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            // clothes ceiling books fridge tv paper towel shower_curtain box whiteboard
            0.5, 0.2, 0.5, 0.5, 0.5, 0.3, 0.5, 0.5, 0.5, 0.5,
            // person night_stand toilet sink lamp bathtub bag
            0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
}

std::vector<int> protocolObjectClasses() {
    // cabinet bed chair sofa table door window bookshelf picture counter desk
    // shelves dresser fridge tv whiteboard night_stand toilet sink bathtub
    return {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 23, 24, 29, 31, 32, 33, 35};
}

namespace {

std::string yamlList(const std::vector<int>& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(values[i]);
    }
    return out + "]";
}

std::string yamlList(const std::vector<double>& values) {
    std::string out = "[";
    char buf[32];
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%.10g", values[i]);
        out += std::string(i ? ", " : "") + buf;
    }
    return out + "]";
}

/// A YAML value as one line of text that parses back to the same value.
std::string yamlText(const YAML::Node& node) {
    YAML::Emitter out;
    out.SetSeqFormat(YAML::Flow);
    out.SetMapFormat(YAML::Flow);
    out << node;
    return out.c_str();
}

/// The entries of a map node, in file order.
bool readKeyValues(const YAML::Node& node, const std::string& section, KeyValueList& out,
                   std::string& error) {
    if (!node.IsMap()) {
        error = section + " must be a map";
        return false;
    }
    out.clear();
    for (const auto& kv : node) {
        out.emplace_back(kv.first.as<std::string>(), yamlText(kv.second));
    }
    return true;
}

}  // namespace

std::string checkBudgetsAndClock(const SimConfig& config) {
    if (!(config.budget_path_m >= 0.0) || !(config.budget_time_s >= 0.0) ||
        config.budget_steps < 0) {
        return "a budget is negative (budget.path_length_m, budget.time_s, budget.max_steps)";
    }
    if (!(config.path_range_m >= 0.0) || !(config.pathRange() > 0.0)) {
        return "no path budget (budget.path_length_m 0) needs metrics.path_range_m > 0, the "
               "integration range of Cov.Rate and EpAUC";
    }
    if (!(config.goal_overhead_s >= 0.0) || !(config.speed_m_s > 0.0) ||
        !(config.yaw_rate_rad_s > 0.0) || !(config.plan_time_s >= 0.0)) {
        return "invalid clock (motion.goal_overhead_s >= 0, speed_m_s > 0, yaw_rate_rad_s > 0, "
               "plan_time_s >= 0)";
    }
    if (!(config.time_horizon_s > 0.0) || config.quality_checkpoints < 0 ||
        config.quality_checkpoints > 64) {
        return "invalid metrics.time_horizon_s (> 0) or metrics.quality_checkpoints (0 .. 64)";
    }
    for (double t : config.coverage_times) {
        if (!(t > 0.0)) {
            return "metrics.coverage_times_s must be > 0";
        }
    }
    return "";
}

SimConfig defaultSimConfig() {
    SimConfig c;
    // Object layer in the sun37 class space. Structural: wall, floor,
    // ceiling. table + desk are one object, as in the live defaults.
    const std::string object_classes = yamlList(protocolObjectClasses());
    c.objects_overrides = {
        {"loop_closure_mode", "correct_robot"},
        // Only a loop closure (drift variance above tau_lc) corrects the robot.
        {"correct_robot_min_drift_var", "0.25"},
        {"num_classes", std::to_string(kNumSun37)},
        {"object_classes", object_classes},
        {"structural_classes", "[0, 1, 21]"},
        {"merge_groups", "[[6, 13]]"},
        {"cuboid_classes", object_classes},
        {"cylinder_classes", "[]"},
        // The simulated drift is planar and grows with distance only.
        {"q_z", "0.0"},
        {"q_psi_r", "0.0"},
    };
    // Protocol-forced planner keys (the names of config/helix_params.yaml).
    c.helix_forced = {
        {"map_resolution", "0.05"},
        {"obs_decay", "0.9"},
        {"sensor_range", "4.5"},
        {"sensor_fov_h", "1.5184364492"},      // 87 deg
        {"sensor_fov_v", "1.0122909662"},      // 58 deg
        {"mount_pitch_down", "0.3490658504"},  // 20 deg
        {"body_collision", "any_cell"},
        {"use_occupancy", "true"},
        {"task_relevance", yamlList(protocolTaskRelevance())},
    };
    // Evidential source only, EMA 0.9 (= HELIX gamma), functional layer on
    // with sun37 sets: floor and floor_mat traversable, every other class an
    // obstacle for a flying camera.
    std::string obstacles = "[";
    for (int k = 0; k < kNumSun37; ++k) {
        if (k == 1 || k == 19) {
            continue;
        }
        obstacles += (obstacles.size() > 1 ? "," : "") + std::to_string(k);
    }
    obstacles += "]";
    c.mapper_overrides = {
        {"uncertainty.use_evidential", "true"},
        {"uncertainty.use_coherence", "false"},
        {"uncertainty.use_geometric", "false"},
        {"uncertainty.use_temporal", "false"},
        {"map.evidential_ema_decay", "0.9"},
        {"functional.enable", "true"},
        {"functional.traversable_classes", "[1,19]"},
        {"functional.obstacle_classes", obstacles},
    };
    c.scored_classes = protocolClasses();
    c.coverage_lengths = {5.0, 10.0, 20.0};
    c.coverage_times = {30.0, 60.0, 90.0, 120.0};
    c.val_rooms = {"0019", "0426", "0549"};
    return c;
}

bool loadSimConfig(const std::string& path, SimConfig& config, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = path + ": " + message;
        }
        return false;
    };
    std::string text;
    if (!readFile(path, text)) {
        return fail("cannot read");
    }
    config = defaultSimConfig();
    config.path = path;
    try {
        const YAML::Node root = YAML::Load(text);
        std::string err;
        if (!checkKeys(root, "",
                       {"camera", "noise", "platform", "mapper", "semantic", "budget", "episode",
                        "motion", "metrics", "replay", "split", "sim", "helix"},
                       err)) {
            return fail(err);
        }
        if (const YAML::Node n = root["camera"]) {
            if (!checkKeys(n, "camera",
                           {"width", "height", "hfov_deg", "vfov_deg", "range_min", "range_max",
                            "mount_pitch_deg"},
                           err)) {
                return fail(err);
            }
            read(n, "width", config.camera.width);
            read(n, "height", config.camera.height);
            read(n, "hfov_deg", config.camera.hfov_deg);
            read(n, "vfov_deg", config.camera.vfov_deg);
            read(n, "range_min", config.camera.range_min);
            read(n, "range_max", config.camera.range_max);
            read(n, "mount_pitch_deg", config.camera.mount_pitch_deg);
        }
        if (const YAML::Node n = root["noise"]) {
            if (!checkKeys(n, "noise",
                           {"enabled", "sigma_base", "sigma_quadratic", "dropout_probability",
                            "max_incidence_deg"},
                           err)) {
                return fail(err);
            }
            read(n, "enabled", config.noise.enabled);
            read(n, "sigma_base", config.noise.sigma_base);
            read(n, "sigma_quadratic", config.noise.sigma_quadratic);
            read(n, "dropout_probability", config.noise.dropout_probability);
            read(n, "max_incidence_deg", config.noise.max_incidence_deg);
        }
        if (const YAML::Node n = root["platform"]) {
            if (!checkKeys(n, "platform", {"z_flight"}, err)) {
                return fail(err);
            }
            read(n, "z_flight", config.z_flight);
        }
        if (const YAML::Node n = root["mapper"]) {
            if (!checkKeys(n, "mapper", {"base_config", "overrides", "bounds"}, err)) {
                return fail(err);
            }
            read(n, "base_config", config.base_config);
            if (const YAML::Node o = n["overrides"]) {
                config.mapper_overrides.clear();
                for (const auto& item : o) {
                    const std::string kv = item.as<std::string>();
                    const std::size_t eq = kv.find('=');
                    if (eq == std::string::npos) {
                        return fail("mapper.overrides entry needs key=value: " + kv);
                    }
                    config.mapper_overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
                }
            }
            if (const YAML::Node b = n["bounds"]) {
                if (!checkKeys(b, "mapper.bounds", {"margin_xy", "z_min", "z_max"}, err)) {
                    return fail(err);
                }
                read(b, "margin_xy", config.bounds_margin_xy);
                read(b, "z_min", config.bounds_z_min);
                read(b, "z_max", config.bounds_z_max);
            }
        }
        if (const YAML::Node n = root["semantic"]) {
            if (!checkKeys(n, "semantic", {"model", "oracle_vacuity"}, err)) {
                return fail(err);
            }
            read(n, "model", config.semantic.model);
            read(n, "oracle_vacuity", config.semantic.oracle_vacuity);
        }
        if (const YAML::Node n = root["budget"]) {
            if (!checkKeys(n, "budget", {"path_length_m", "max_steps", "time_s"}, err)) {
                return fail(err);
            }
            read(n, "path_length_m", config.budget_path_m);
            read(n, "max_steps", config.budget_steps);
            read(n, "time_s", config.budget_time_s);
        }
        if (const YAML::Node n = root["episode"]) {
            if (!checkKeys(n, "episode", {"start_panorama_frames", "no_goal_stop"}, err)) {
                return fail(err);
            }
            read(n, "start_panorama_frames", config.start_panorama_frames);
            read(n, "no_goal_stop", config.no_goal_stop);
        }
        if (const YAML::Node n = root["motion"]) {
            if (!checkKeys(n, "motion",
                           {"frame_spacing_m", "frame_period_s", "goal_overhead_s", "speed_m_s",
                            "yaw_rate_rad_s", "plan_time_s"},
                           err)) {
                return fail(err);
            }
            read(n, "frame_spacing_m", config.frame_spacing_m);
            read(n, "frame_period_s", config.frame_period_s);
            read(n, "goal_overhead_s", config.goal_overhead_s);
            read(n, "speed_m_s", config.speed_m_s);
            read(n, "yaw_rate_rad_s", config.yaw_rate_rad_s);
            read(n, "plan_time_s", config.plan_time_s);
        }
        if (const YAML::Node n = root["metrics"]) {
            if (!checkKeys(n, "metrics",
                           {"scored_classes", "coverage_lengths_m", "path_range_m",
                            "time_horizon_s", "coverage_times_s", "quality_checkpoints"},
                           err)) {
                return fail(err);
            }
            read(n, "scored_classes", config.scored_classes);
            read(n, "coverage_lengths_m", config.coverage_lengths);
            read(n, "path_range_m", config.path_range_m);
            read(n, "time_horizon_s", config.time_horizon_s);
            read(n, "coverage_times_s", config.coverage_times);
            read(n, "quality_checkpoints", config.quality_checkpoints);
        }
        if (const YAML::Node n = root["replay"]) {
            if (!checkKeys(n, "replay", {"frame_rate_hz"}, err)) {
                return fail(err);
            }
            read(n, "frame_rate_hz", config.replay_frame_rate_hz);
        }
        if (const YAML::Node n = root["split"]) {
            if (!checkKeys(n, "split", {"val_rooms"}, err)) {
                return fail(err);
            }
            read(n, "val_rooms", config.val_rooms);
        }
        if (const YAML::Node n = root["sim"]) {
            if (!checkKeys(n, "sim", {"drift", "free_space", "target_memory", "objects"}, err)) {
                return fail(err);
            }
            if (const YAML::Node d = n["drift"]) {
                if (!checkKeys(d, "sim.drift", {"q_xy", "q_psi_per_q_xy"}, err)) {
                    return fail(err);
                }
                read(d, "q_xy", config.drift_q_xy);
                read(d, "q_psi_per_q_xy", config.drift_q_psi_per_q_xy);
            }
            if (const YAML::Node f = n["free_space"]) {
                if (!checkKeys(f, "sim.free_space",
                               {"resolution", "carve_no_return", "carve_max_range"}, err)) {
                    return fail(err);
                }
                read(f, "resolution", config.free_space_resolution);
                read(f, "carve_no_return", config.free_space_carve_no_return);
                read(f, "carve_max_range", config.free_space_carve_max_range);
            }
            if (const YAML::Node t = n["target_memory"]) {
                if (!checkKeys(t, "sim.target_memory", {"radius", "max_attempts"}, err)) {
                    return fail(err);
                }
                read(t, "radius", config.target_memory_radius);
                read(t, "max_attempts", config.target_memory_max_attempts);
            }
            if (const YAML::Node o = n["objects"]) {
                if (!checkKeys(o, "sim.objects", {"enabled", "base_config", "overrides"}, err)) {
                    return fail(err);
                }
                read(o, "enabled", config.objects_enabled);
                read(o, "base_config", config.objects_base_config);
                if (const YAML::Node v = o["overrides"]) {
                    if (!readKeyValues(v, "sim.objects.overrides", config.objects_overrides,
                                       err)) {
                        return fail(err);
                    }
                }
            }
        }
        if (const YAML::Node n = root["helix"]) {
            if (!checkKeys(n, "helix", {"params", "forced"}, err)) {
                return fail(err);
            }
            read(n, "params", config.helix_params);
            if (const YAML::Node v = n["forced"]) {
                if (!readKeyValues(v, "helix.forced", config.helix_forced, err)) {
                    return fail(err);
                }
            }
        }
    } catch (const YAML::Exception& e) {
        return fail(e.what());
    }
    if (config.camera.width <= 0 || config.camera.height <= 0 ||
        !(config.camera.range_max > config.camera.range_min) || !(config.budget_path_m >= 0.0) ||
        !(config.bounds_margin_xy > 0.0) || !(config.bounds_z_max > config.bounds_z_min) ||
        !(config.replay_frame_rate_hz > 0.0) || !(config.drift_q_xy >= 0.0) ||
        !(config.drift_q_psi_per_q_xy >= 0.0) || !(config.free_space_resolution > 0.0) ||
        !(config.target_memory_radius >= 0.0) || config.target_memory_max_attempts < 0 ||
        config.budget_steps < 0 || config.start_panorama_frames < 1) {
        return fail("invalid value");
    }
    const std::string budget_error = checkBudgetsAndClock(config);
    if (!budget_error.empty()) {
        return fail(budget_error);
    }
    for (int c : config.scored_classes) {
        if (c < 0 || c >= kNumSun37) {
            return fail("metrics.scored_classes out of range");
        }
    }

    config.base_config_path = config.base_config.rfind('/', 0) == 0
                                  ? config.base_config
                                  : directoryOf(path) + "/" + config.base_config;
    std::string base_text;
    if (!readFile(config.base_config_path, base_text)) {
        return fail("cannot read base config " + config.base_config_path);
    }
    uint64_t hash = fnv1a64(base_text, fnv1a64(text));
    // The object-layer and planner files change a result too. A missing file
    // is not an error here: only the runs that need it read it.
    const auto resolve = [&](const std::string& name) {
        return name.rfind('/', 0) == 0 ? name : directoryOf(path) + "/" + name;
    };
    config.objects_config_path = resolve(config.objects_base_config);
    config.helix_params_path = resolve(config.helix_params);
    for (const std::string& extra : {config.objects_config_path, config.helix_params_path}) {
        std::string extra_text;
        if (readFile(extra, extra_text)) {
            hash = fnv1a64(extra_text, hash);
        }
    }
    config.hash = hex64(hash);
    return true;
}

std::string splitOfScan(const SimConfig& config, const std::string& scan) {
    // sceneRRRR_xx -> RRRR
    std::string room;
    if (scan.rfind("scene", 0) == 0 && scan.size() >= 9) {
        room = scan.substr(5, 4);
    }
    for (const std::string& r : config.val_rooms) {
        if (r == room) {
            return "VAL";
        }
    }
    return "TEST";
}

}  // namespace helix_sim
