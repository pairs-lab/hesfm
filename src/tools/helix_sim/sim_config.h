/**
 * @file sim_config.h
 * @brief Protocol configuration of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * Reads config/helix_sim_scannet.yaml: the camera, the depth noise, the
 * platform, the mapper base config and its overrides, the map bounds, the
 * semantic input model, the budgets and the scored classes. The defaults of
 * SimConfig are the pre-registered protocol; the YAML documents them and is
 * hashed into every result.
 */

#ifndef HESFM_HELIX_SIM_SIM_CONFIG_H
#define HESFM_HELIX_SIM_SIM_CONFIG_H

#include "helix_sim/camera.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/semantic_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace helix_sim {

struct SimConfig {
    // ---- sensor and platform ----
    CameraModel camera;
    DepthNoiseModel noise;
    double z_flight = 1.2;            ///< [m]

    // ---- mapper ----
    std::string base_config = "benchmark_scannet.yaml";  ///< resolved against the YAML's directory
    OverrideList mapper_overrides;    ///< "section.key=value", hesfm_benchmark --set names
    double bounds_margin_xy = 12.0;   ///< [m] half side of the map box around the start
    double bounds_z_min = -1.0;       ///< [m]
    double bounds_z_max = 4.0;        ///< [m]

    // ---- semantic input ----
    SemanticModelConfig semantic;

    // ---- budgets and motion ----
    double budget_path_m = 20.0;      ///< path length budget and integration range B
    int budget_steps = 30;            ///< planner steps (not used by the human replay)
    double frame_spacing_m = 0.5;     ///< frames along a planned path

    // ---- metrics ----
    std::vector<int> scored_classes;        ///< sun37 ids of the scored protocol classes
    std::vector<double> coverage_lengths;   ///< report C_s at these path lengths [m]

    // ---- human replay ----
    double replay_frame_rate_hz = 30.0;     ///< ScanNet sensor rate (simulated time)

    // ---- split ----
    std::vector<std::string> val_rooms;     ///< room ids, e.g. "0019"

    // ---- provenance ----
    std::string path;                 ///< YAML file, empty for built-in defaults
    std::string base_config_path;     ///< resolved base config
    std::string hash;                 ///< FNV-1a 64 of the YAML and the base config, hex
};

/// Built-in protocol defaults (what config/helix_sim_scannet.yaml spells out).
SimConfig defaultSimConfig();

/// Load a simulator YAML. An unknown key is an error (a typo must not pass
/// silently). `base_config_path` and `hash` are filled.
bool loadSimConfig(const std::string& path, SimConfig& config, std::string* error = nullptr);

/// "VAL" if the room of `scan` (sceneRRRR_xx) is a validation room, else "TEST".
std::string splitOfScan(const SimConfig& config, const std::string& scan);

/// FNV-1a 64-bit hash, continued from `seed`.
uint64_t fnv1a64(const std::string& bytes, uint64_t seed = 0xcbf29ce484222325ULL);

/// 16 lower-case hex digits.
std::string hex64(uint64_t value);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_SIM_CONFIG_H
