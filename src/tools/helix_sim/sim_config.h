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
 *
 * config/helix_sim_scannet_time.yaml is the second protocol (experiment 2):
 * the same file with a mission-time budget instead of the path budget
 * (budget.time_s, budget.path_length_m 0), the clock measured on the lab UAV
 * flight stack (motion.goal_overhead_s, speed_m_s, yaw_rate_rad_s), planning
 * free on the clock (motion.plan_time_s 0) and the path-axis integration
 * range kept (metrics.path_range_m). Every key it adds has a default that is
 * the first protocol, so the first file gives the results it always gave.
 */

#ifndef HESFM_HELIX_SIM_SIM_CONFIG_H
#define HESFM_HELIX_SIM_SIM_CONFIG_H

#include "helix_sim/camera.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/semantic_model.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace helix_sim {

/// Ordered "key -> value" pairs; a value is YAML text ("0.05", "[1, 2]").
using KeyValueList = std::vector<std::pair<std::string, std::string>>;

/// The sun37 task-relevance table of the protocol (37 values).
std::vector<double> protocolTaskRelevance();

/// The sun37 classes that may form object landmarks (protocol).
std::vector<int> protocolObjectClasses();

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
    /// Path length budget [m]; 0 = none (then path_range_m must be set). Also
    /// the integration range B of Cov.Rate and EpAUC unless path_range_m is.
    double budget_path_m = 20.0;
    /// Mission-time budget [s of simulated time]; 0 = none. The clock is the
    /// executor's (executor.h): the start panorama is on it, and the step
    /// that would pass the budget is cut where the clock reaches it.
    double budget_time_s = 0.0;
    /// Planner steps (not used by the human replay). 200: the path budget,
    /// not the step count, ends a normal episode (protocol amendment A6).
    int budget_steps = 200;
    double frame_spacing_m = 0.5;     ///< frames along a planned path
    /// Frames at a fixed rate in time instead: one every frame_period_s
    /// seconds of the mission clock, wherever the camera is, also while the
    /// robot turns (executor.h). 0 = off: frames by frame_spacing_m.
    double frame_period_s = 0.0;

    // ---- clock of planned episodes (executor.h) ----
    /// One motion (an executed goal, a fallback rotation, one turn of the
    /// start panorama) costs goal_overhead_s + path / speed_m_s +
    /// |turn| / yaw_rate_rad_s; a planning step adds plan_time_s.
    double goal_overhead_s = 0.0;     ///< [s] per motion, spent before the robot moves
    double speed_m_s = 0.5;           ///< [m/s] flying
    double yaw_rate_rad_s = 0.6;      ///< [rad/s] turning
    double plan_time_s = 2.0;         ///< [s] charged per planning step

    // ---- start and stop rules of planned episodes (executor.h) ----
    /// Frames of the in-place 360 deg scan at the start pose before the first
    /// planning step (the start frame included); 1 = the start frame only.
    int start_panorama_frames = 4;
    /// Stop with "no_goal" when the policy offered no goal in each of the
    /// last max_fallbacks planning steps; false: such a stop is "stuck".
    bool no_goal_stop = true;

    // ---- metrics ----
    std::vector<int> scored_classes;        ///< sun37 ids of the scored protocol classes
    std::vector<double> coverage_lengths;   ///< report C_s at these path lengths [m]
    /// Integration range B of Cov.Rate and EpAUC [m]; 0 = budget_path_m.
    double path_range_m = 0.0;
    /// T of the coverage AUC over simulated time (cov_time_auc) and of the
    /// quality checkpoints when there is no time budget.
    double time_horizon_s = 120.0;
    std::vector<double> coverage_times;     ///< report C_s at these simulated times [s]
    /// Map-quality checkpoints at the simulated times T j / n, j = 1 .. n
    /// (4: T/4, T/2, 3T/4, T); 0 = none. They only read the map.
    int quality_checkpoints = 4;

    // ---- human replay ----
    double replay_frame_rate_hz = 30.0;     ///< ScanNet sensor rate (simulated time)

    // ---- split ----
    std::vector<std::string> val_rooms;     ///< room ids, e.g. "0019"

    // ---- shared layers (helix_sim/layers.h) ----
    /// Simulated odometry drift: variance of the pose-estimate error per
    /// metre travelled, per axis [m^2/m]. Protocol levels 0, 0.0125, 0.025.
    double drift_q_xy = 0.0125;
    /// Yaw drift q_psi [rad^2/m] = this ratio x drift_q_xy (3e-4 at 0.01).
    double drift_q_psi_per_q_xy = 0.03;
    double free_space_resolution = 0.1;     ///< [m] voxel of the free-space layer
    /// Carve free space along the pixels without a depth return, out to
    /// camera.range_max. false (the protocol): such a pixel integrates nothing,
    /// as a mapper fed by a real depth camera does with invalid depth.
    bool free_space_carve_no_return = false;
    /// Carve free space out to camera.range_max along the pixels whose first
    /// surface lies beyond range_max (a max-range ray, as the library and the
    /// live node treat it); a ray that leaves the mesh still carves nothing.
    /// The rays are then traced without a range limit. false: both kinds
    /// carve nothing (unless carve_no_return).
    bool free_space_carve_max_range = true;
    /// Target memory shared by every method that plans on clusters (HELIX
    /// tiers 3 and 4, nearest_frontier, fuel_style); see helix_policy.h. They
    /// become the planner keys target_memory_radius and target_max_attempts.
    double target_memory_radius = 0.5;      ///< [m] centroids this close are one target
    int target_memory_max_attempts = 2;     ///< attempts before a target is blocked, 0 = off
    bool objects_enabled = true;            ///< run the object layer
    std::string objects_base_config = "helix_objects.yaml";  ///< next to the YAML
    /// Flat "key -> YAML value" pairs applied after the base file, in order.
    KeyValueList objects_overrides;

    // ---- HELIX planner (helix_sim/helix_policy.h) ----
    std::string helix_params = "helix_params.yaml";          ///< next to the YAML
    /// Protocol-forced planner keys, applied after helix_params, in order.
    KeyValueList helix_forced;
    /// Command-line overrides ("--set helix.<key>=<value>"), applied last.
    KeyValueList helix_overrides;

    // ---- provenance ----
    std::string path;                 ///< YAML file, empty for built-in defaults
    std::string base_config_path;     ///< resolved base config
    std::string objects_config_path;  ///< resolved objects_base_config
    std::string helix_params_path;    ///< resolved helix_params
    /// FNV-1a 64 of the YAML, the mapper base config and, when they can be
    /// read, the object-layer and planner parameter files; hex.
    std::string hash;

    /// q_psi [rad^2/m] of the simulated drift.
    double driftQPsi() const { return drift_q_psi_per_q_xy * drift_q_xy; }
    /// Integration range B of Cov.Rate and EpAUC [m].
    double pathRange() const { return path_range_m > 0.0 ? path_range_m : budget_path_m; }
    /// T of cov_time_auc and of the quality checkpoints [s]: the time budget,
    /// else time_horizon_s.
    double timeRange() const { return budget_time_s > 0.0 ? budget_time_s : time_horizon_s; }
};

/// Built-in protocol defaults (what config/helix_sim_scannet.yaml spells out).
SimConfig defaultSimConfig();

/// Empty if the budgets, the clock and the time metrics of `config` are valid,
/// else what is wrong. loadSimConfig() calls it; a caller that changes these
/// values afterwards (command-line overrides) calls it again.
std::string checkBudgetsAndClock(const SimConfig& config);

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
