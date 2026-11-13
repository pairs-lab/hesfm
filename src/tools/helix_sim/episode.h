/**
 * @file episode.h
 * @brief One simulated episode: render -> semantic model -> mapper -> metrics.
 * @author Anonymous Authors
 * @date 2026
 *
 * An Episode owns the mapper, the coverage tracker and the step log of one
 * run. The caller (a planner executor or the human replay) decides where the
 * camera goes and calls observe() once per frame with the cumulative path
 * length and simulated time. finish() computes the path-length integrals and
 * the final semantic evaluation.
 *
 * Outputs
 *   step log   one JSON object per line (pose, path length, simulated time,
 *              C_s, C_m, K, cells, counts, per-stage ms)
 *   result     one JSON document: provenance, protocol, budget, final metrics
 *              and an `aggregate.metrics` block in the layout that
 *              scripts/benchmark/pool_folds.py pools.
 * Everything that can differ between two runs of the same seed (timing, load
 * average, wall clock, output paths) is under the single key "volatile", in
 * the step log and in the result, so two runs compare byte for byte once
 * that key is dropped.
 */

#ifndef HESFM_HELIX_SIM_EPISODE_H
#define HESFM_HELIX_SIM_EPISODE_H

#include "helix_sim/camera.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/metrics.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include <Eigen/Geometry>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Records
// =============================================================================

struct StepRecord {
    int step = 0;               ///< frame counter of the episode, from 0
    int source_frame = -1;      ///< real frame index (human replay), else -1
    int64_t noise_step = 0;     ///< depth-noise key
    int64_t noise_frame = 0;    ///< depth-noise key

    Eigen::Vector3d position = Eigen::Vector3d::Zero();  ///< sensor centre, world
    double yaw = 0.0;           ///< heading of the boresight [rad]
    double pitch_down = 0.0;    ///< boresight tilt below the horizon [rad]

    double path_length = 0.0;   ///< cumulative [m]
    double sim_time = 0.0;      ///< cumulative [s]

    double c_s = 0.0;           ///< sensor coverage
    double c_m = 0.0;           ///< map coverage
    double k = 1.0;             ///< mean vacuity over V_obs, unobserved = 1
    double mean_observed_vacuity = 0.0;
    std::size_t cells = 0;           ///< SemanticMap::getNumCells()
    std::size_t observed_cells = 0;  ///< cells in the planner view (0 if no snapshot)

    int in_range = 0;           ///< noise-free in-range hits of the frame
    int returns = 0;            ///< noisy depth returns
    int points = 0;             ///< semantic points given to the mapper
    int primitives_built = 0;
    int primitives = 0;         ///< primitives that reached the map
    int new_voxels = 0;         ///< V_obs voxels hit for the first time

    // ---- volatile ----
    double ms_render = 0.0;
    double ms_semantic = 0.0;
    double ms_mapper = 0.0;
    double ms_snapshot = 0.0;
    double ms_metrics = 0.0;
};

/// One step as a JSON object (one line, no newline).
std::string stepJson(const StepRecord& record);

struct StageTiming {
    double mean = 0.0;
    double max = 0.0;
    double total = 0.0;
};

struct EpisodeResult {
    int frames = 0;
    double path_length = 0.0;
    double sim_time = 0.0;
    double budget = 0.0;        ///< integration range B [m]

    double c_s = 0.0;
    double c_m = 0.0;
    double k = 1.0;
    double mean_observed_vacuity = 0.0;
    double c_m_labelled = 0.0;  ///< C_m over the V_obs voxels with a label (not ignore)
    double k_labelled = 1.0;    ///< K over the same voxels
    std::size_t num_observable_labelled = 0;
    double cov_rate = 0.0;      ///< (1/B) integral of C_s
    double ep_auc = 0.0;        ///< 1 - (1/B) integral of K
    std::vector<double> coverage_lengths;  ///< [m]
    std::vector<double> c_s_at;            ///< C_s at coverage_lengths
    double l80 = -1.0;          ///< path length where C_s reaches 0.8, -1 = never
    double l90 = -1.0;

    std::size_t cells = 0;
    std::size_t observed_cells = 0;
    double mean_cell_vacuity = 0.0;  ///< mean over the cells of the final map
    double mean_cell_entropy = 0.0;  ///< mean normalised class entropy of the cells
    std::size_t lethal_cells = 0;    ///< nav_cost >= 90
    std::size_t free_cells = 0;      ///< nav_cost in [0, 50]
    std::size_t num_observable = 0;  ///< |V_obs|
    std::size_t num_hit = 0;

    long long points_total = 0;
    long long primitives_built_total = 0;
    long long primitives_total = 0;
    long long hits_outside_gt = 0;
    long long hits_not_observable = 0;
    long long in_range_hits = 0;

    VoxelEvalCounts eval_counts;
    EvalMetrics metrics_all;       ///< unobserved = wrong (primary)
    EvalMetrics metrics_observed;  ///< observed queries only (secondary)

    /// The planner view against SemanticMap::getCell on the final map.
    double c_m_snapshot = 0.0;
    double k_snapshot = 1.0;
    bool snapshot_matches = false;  ///< same number of observed V_obs voxels

    // ---- volatile ----
    StageTiming ms_render, ms_semantic, ms_mapper, ms_snapshot, ms_metrics;
    double ms_final_eval = 0.0;
};

/// The deterministic part of an EpisodeResult as a JSON object.
std::string resultJson(const EpisodeResult& result);

/// The timing part of an EpisodeResult as a JSON object (volatile).
std::string timingJson(const EpisodeResult& result);

// =============================================================================
// Episode
// =============================================================================

class Episode {
public:
    /// All references must outlive the episode. `noise_seed` seeds the depth
    /// noise (with the noise step and frame given to observe()).
    Episode(const SimConfig& config, const MapperSettings& mapper, const Scene& scene,
            const VoxelSet& voxels, SemanticModel& model, const MapBounds& bounds,
            uint64_t noise_seed);

    /// Write every step to `path` as it happens (JSON lines).
    bool openStepLog(const std::string& path, std::string* error = nullptr);

    /// Build the planner view after every frame (default true). Without it
    /// snapshot() is only refreshed by refreshSnapshot().
    void setSnapshotEachStep(bool enabled) { snapshot_each_step_ = enabled; }

    /// Render one frame at `body_pose` with `renderer`, fuse it and measure.
    /// `path_length` and `sim_time` are cumulative values at this frame.
    const StepRecord& observe(const Renderer& renderer, const Eigen::Isometry3d& body_pose,
                              double path_length, double sim_time, int64_t noise_step,
                              int64_t noise_frame, int source_frame = -1);

    /// Rebuild the planner view from the current map.
    void refreshSnapshot();

    /// Final metrics. Can be called once the last frame is in.
    EpisodeResult finish();

    MapperAdapter& mapper() { return mapper_; }
    const MapperAdapter& mapper() const { return mapper_; }
    const MapSnapshot& snapshot() const { return snapshot_; }
    const CoverageTracker& coverage() const { return coverage_; }
    const std::vector<StepRecord>& steps() const { return steps_; }
    const RenderedFrame& lastFrame() const { return frame_; }
    const MapperFrame& lastMapperFrame() const { return mapper_frame_; }
    uint64_t noiseSeed() const { return noise_seed_; }

private:
    const SimConfig& config_;
    const Scene& scene_;
    const VoxelSet& voxels_;
    SemanticModel& model_;
    MapperAdapter mapper_;
    CoverageTracker coverage_;
    MapSnapshot snapshot_;
    uint64_t noise_seed_;
    bool snapshot_each_step_ = true;

    RenderedFrame frame_;
    MapperFrame mapper_frame_;
    std::vector<StepRecord> steps_;
    std::ofstream step_log_;
};

// =============================================================================
// Provenance
// =============================================================================

struct Provenance {
    std::string git_hash = "unknown";  ///< HEAD of the tree that holds the config
    bool git_dirty = false;            ///< tracked files modified
    std::string config_hash;           ///< SimConfig::hash
    std::string config_file;           ///< base name of the simulator YAML
    std::string base_config_file;      ///< base name of the mapper YAML
    OverrideList overrides;
    uint64_t noise_seed = 0;
    long long mapper_random_seed = -1;
    int omp_threads = 1;
};

/// HEAD hash and dirty flag of the git tree that contains `directory`
/// ("unknown" when git or the tree is not available).
void readGitState(const std::string& directory, std::string& hash, bool& dirty);

/// OpenMP thread limit of this process (OMP_NUM_THREADS / omp_get_max_threads).
int ompThreadLimit();

/// 1, 5 and 15 minute load averages as a JSON array.
std::string loadAverageJson();

std::string provenanceJson(const Provenance& provenance);

/// The protocol constants of a run as a JSON object.
std::string protocolJson(const SimConfig& config, const MapperSettings& mapper,
                         const MapBounds& bounds, const CameraModel& camera);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_EPISODE_H
