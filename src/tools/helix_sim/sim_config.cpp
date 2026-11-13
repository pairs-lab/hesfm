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

SimConfig defaultSimConfig() {
    SimConfig c;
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
                       {"camera", "noise", "platform", "mapper", "semantic", "budget", "motion",
                        "metrics", "replay", "split"},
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
            if (!checkKeys(n, "budget", {"path_length_m", "max_steps"}, err)) {
                return fail(err);
            }
            read(n, "path_length_m", config.budget_path_m);
            read(n, "max_steps", config.budget_steps);
        }
        if (const YAML::Node n = root["motion"]) {
            if (!checkKeys(n, "motion", {"frame_spacing_m"}, err)) {
                return fail(err);
            }
            read(n, "frame_spacing_m", config.frame_spacing_m);
        }
        if (const YAML::Node n = root["metrics"]) {
            if (!checkKeys(n, "metrics", {"scored_classes", "coverage_lengths_m"}, err)) {
                return fail(err);
            }
            read(n, "scored_classes", config.scored_classes);
            read(n, "coverage_lengths_m", config.coverage_lengths);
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
    } catch (const YAML::Exception& e) {
        return fail(e.what());
    }
    if (config.camera.width <= 0 || config.camera.height <= 0 ||
        !(config.camera.range_max > config.camera.range_min) || !(config.budget_path_m > 0.0) ||
        !(config.bounds_margin_xy > 0.0) || !(config.bounds_z_max > config.bounds_z_min) ||
        !(config.replay_frame_rate_hz > 0.0)) {
        return fail("invalid value");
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
    config.hash = hex64(fnv1a64(base_text, fnv1a64(text)));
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
