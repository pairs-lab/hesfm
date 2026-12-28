/**
 * @file mapper_adapter.h
 * @brief In-process HESFM mapper for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * Drives hesfm::HESFMPipeline the way src/tools/hesfm_benchmark.cpp does:
 * the same point construction from a frame (alpha floor 1, class = argmax,
 * confidence = max alpha / S, vacuity = C / S, evidence = alpha - 1) and the
 * same per-frame path (uncertainty decomposition, primitives, functional
 * attributes, the per-frame percentile gate, SemanticMap::update). The stock
 * benchmark binary stays untouched; the pieces needed here are copied.
 *
 * Configuration = a base HESFM YAML (config/benchmark_scannet.yaml) plus a
 * list of "section.key=value" overrides with the key names of
 * hesfm_benchmark's --set, so one list configures both binaries.
 *
 * Map lattice: the map origin is snapped to a multiple of the resolution, so
 * map cell (i, j, k) is simulator voxel floor(coordinate / resolution) and
 * hesfm::HelixMapView (which uses that same rule) lines up with the ground
 * truth voxels.
 *
 * Entropy: MapperAdapter::snapshot() writes the normalised Shannon entropy of
 * each cell's class posterior into hesfm::HelixCell::entropy and keeps the
 * same value in a side table keyed like the map view (MapSnapshot::entropy).
 *
 * Observation count: hesfm::HelixCell::num_obs is the number of FRAMES that
 * updated the cell. The mapper's own CellState::observation_count cannot be
 * used for it: SemanticMap::update() increments it once per primitive whose
 * kernel reaches the cell, several times per frame. The adapter therefore
 * counts frames itself: after every insert() it takes the cells the update
 * touched (SemanticMap::popDirtyViews(), which nothing else reads) and adds
 * one to each. The mapper is not changed.
 */

#ifndef HESFM_HELIX_SIM_MAPPER_ADAPTER_H
#define HESFM_HELIX_SIM_MAPPER_ADAPTER_H

#include "helix_sim/metrics.h"
#include "helix_sim/semantic_model.h"

#include "hesfm/helix_utility.h"
#include "hesfm/hesfm.h"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace helix_sim {

using OverrideList = std::vector<std::pair<std::string, std::string>>;

// =============================================================================
// Configuration
// =============================================================================

/// Apply one "section.key = value" override. Same key names and value syntax
/// as hesfm_benchmark --set (a subset; an unknown key is an error).
bool applyMapperOverride(hesfm::HESFMConfig& config, const std::string& key,
                         const std::string& value, std::string& error);

struct MapperSettings {
    hesfm::HESFMConfig config;  ///< base YAML + overrides, class count applied
    /// Per-frame gate: drop this share of the most uncertain primitives
    /// (benchmark.drop_top_uncertain_pct of the base YAML, or the override
    /// "benchmark.drop_top_uncertain_pct").
    double drop_top_uncertain_pct = 0.0;
    /// "benchmark.light_map=true": a plain surface map instead of the HESFM
    /// mapper (about a hundred times faster). A voxel holds the class most
    /// points voted for, the frames that hit it and the constant vacuity of
    /// the evidence model. The map metrics (C_m, K, mIoU) are then empty: for
    /// studies that read the coverage of the sensor only.
    bool light_map = false;
    double light_vacuity = 0.1;
    std::string base_config_path;
    OverrideList overrides;
};

/// Load the base YAML the way hesfm_benchmark does (HESFMConfig::loadFromYAML,
/// then map.max_cells, uncertainty.max_density, uncertainty.temporal_resolution,
/// primitives.kmeans_* and benchmark.drop_top_uncertain_pct), apply the
/// overrides, and set the class count. The pseudo key
/// "benchmark.drop_top_uncertain_pct" overrides the gate.
bool loadMapperSettings(const std::string& base_config_path, const OverrideList& overrides,
                        int num_classes, MapperSettings& settings, std::string* error = nullptr);

/// Axis-aligned map volume: [origin, origin + size).
struct MapBounds {
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    Eigen::Vector3d size = Eigen::Vector3d::Zero();
};

/// Protocol bounds: a box centred on the start pose in xy, fixed z range, all
/// faces snapped outwards to the voxel lattice. Uses no ground truth.
MapBounds startCentredBounds(const Eigen::Vector3d& start, double margin_xy, double z_min,
                             double z_max, double resolution);

/// hesfm_benchmark's rule: bounding box of all points and sensor origins of
/// the frames, grown by `margin` on every side (not snapped).
class FrameBoundsAccumulator {
public:
    void add(const MapperFrame& frame);
    bool empty() const { return min_.x() > max_.x(); }
    MapBounds bounds(double margin) const;

private:
    Eigen::Vector3d min_ = Eigen::Vector3d(1e30, 1e30, 1e30);
    Eigen::Vector3d max_ = Eigen::Vector3d(-1e30, -1e30, -1e30);
};

// =============================================================================
// Map snapshot for planners
// =============================================================================

struct MapSnapshot {
    using Key = hesfm::HelixMapView::Key;
    using KeyHash = hesfm::HelixMapView::KeyHash;

    explicit MapSnapshot(double resolution = 0.05) : view(resolution) {}

    /// Every observed map cell: class, confidence, vacuity, conflict, nav_cost.
    hesfm::HelixMapView view;

    /// Normalised Shannon entropy H / ln(C) of each cell's class posterior, in
    /// [0, 1]; same keys as `view`. Never iterated for an output.
    std::unordered_map<Key, float, KeyHash> entropy;

    /// Entropy of the cell holding `position`; 1 (maximum) for an unknown cell.
    float entropyAt(const Eigen::Vector3d& position) const;
    float entropyAt(const Key& key) const;

    /// The three most likely classes of a cell's class posterior, most likely
    /// first (a tie: the lower class id first), and their probabilities. The
    /// rest of the mass is 1 - p[0] - p[1] - p[2]. cls = -1: no such class
    /// (fewer than three classes). For SSMI (ssmi_policy.h), which stores the
    /// three most likely classes of a voxel and lumps the others.
    struct ClassTop3 {
        int16_t cls[3] = {-1, -1, -1};
        float p[3] = {0.0f, 0.0f, 0.0f};
    };
    /// Same keys as `view`. Never iterated for an output without sorting.
    std::unordered_map<Key, ClassTop3, KeyHash> class_top3;
    /// The entry of `key`, nullptr for an unknown cell.
    const ClassTop3* classTop3At(const Key& key) const;

    std::size_t num_cells = 0;        ///< observed cells
    double vacuity_sum = 0.0;         ///< sum over the cells, in sorted key order
    double entropy_sum = 0.0;         ///< sum over the cells, in sorted key order
    std::size_t num_high_vacuity = 0; ///< cells with vacuity > 0.25
    std::size_t num_lethal = 0;       ///< cells with nav_cost >= 90
    std::size_t num_free = 0;         ///< cells with nav_cost in [0, 50]

    /// Histograms over the cells: bin i counts the cells with the value i,
    /// the last bin the cells with kObsBins - 1 or more.
    static constexpr std::size_t kObsBins = 17;
    /// hesfm::HelixCell::num_obs: frames that updated the cell.
    std::array<std::size_t, kObsBins> num_obs_hist{};
    /// The mapper's CellState::observation_count: kernel updates of the cell.
    std::array<std::size_t, kObsBins> mapper_obs_hist{};
    long long num_obs_max = 0;
    long long num_obs_sum = 0;
    long long mapper_obs_max = 0;
    long long mapper_obs_sum = 0;

    /// Written by MapperAdapter::snapshot(): the adapter that filled this
    /// copy last, the number of that call, and the cells it had to write.
    uint64_t adapter_id = 0;
    uint64_t adapter_call = 0;
    std::size_t cells_written = 0;
};

/// MapSnapshot::ClassTop3 of a class probability vector.
MapSnapshot::ClassTop3 classTop3(const Eigen::VectorXd& probabilities);

/// The two observation-count histograms of a snapshot as one JSON object:
/// {"cells", "num_obs": {"mean", "max", "hist"}, "mapper_observation_count":
/// {"mean", "max", "hist"}}.
std::string observationCountJson(const MapSnapshot& snapshot);

/// Map access for the metrics through the planner view (float precision).
MapQuery snapshotQuery(const MapSnapshot& snapshot);

/// Map access for the metrics through the map's own cells, the way
/// hesfm_benchmark evaluates a query point.
MapQuery semanticMapQuery(const hesfm::SemanticMap& map);

/// semanticMapQuery() without the class and its confidence (left at the
/// defaults of CellSample): enough for measureMapCoverage(), which asks for
/// every observable voxel after every frame.
MapQuery semanticMapVacuityQuery(const hesfm::SemanticMap& map);

/// Write the map as hesfm_benchmark --dump-map does (one CSV row per observed
/// cell: x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost), rows sorted.
bool writeMapCsv(const hesfm::SemanticMap& map, const std::string& path,
                 std::string* error = nullptr);

/// File of the map snapshot after frame `step` for a final dump at `path`
/// (--dump-map-every): `path` without a trailing ".csv", "_step", the step
/// with at least three digits, ".csv". "out/map.csv", 7 -> "out/map_step007.csv".
std::string mapDumpStepPath(const std::string& path, int step);

// =============================================================================
// Adapter
// =============================================================================

struct InsertStats {
    int points = 0;            ///< semantic points given to the mapper
    int primitives_built = 0;  ///< primitives of this frame before the gate
    int primitives = 0;        ///< primitives that reached the map update
    double ms = 0.0;           ///< wall time of the mapper call
};

class MapperAdapter {
public:
    MapperAdapter(const MapperSettings& settings, const MapBounds& bounds);

    /// Fuse one frame. A frame with no point is a no-op. Every cell the
    /// update touched gets one more frame in its observation count.
    InsertStats insert(const MapperFrame& frame);

    /// The surface map of MapperSettings::light_map: fuse labelled points seen
    /// from `sensor` (what insert() does with a frame), and forget all of them.
    void insertSurface(const Eigen::Vector3d& sensor, const std::vector<Eigen::Vector3f>& points,
                       const std::vector<uint8_t>& labels);
    void clearSurface();

    /// Build the planner view of the current map. If @p out still holds the
    /// adapter's previous snapshot, only the cells changed since then are
    /// written; the result is the one of a new snapshot in every value (the
    /// iteration order of its hash tables may differ). The caller must not
    /// change @p out between two calls.
    void snapshot(MapSnapshot& out);

    /// Frames that updated the cell with this view key (0: never).
    uint16_t frameCount(const MapSnapshot::Key& key) const;

    /// View bins (hesfm::helixViewBin) from which frames updated the cell
    /// with this view key; 0: never. The planner's HelixCell::view_mask.
    uint32_t viewMask(const MapSnapshot::Key& key) const;

    const hesfm::SemanticMap& map() const;

    /// Append the centres of the cells the updates changed since the last
    /// call (the map's dirty set, the cells whose frame count and view mask
    /// grew) to @p out and forget them.
    void takeChangedCells(std::vector<Eigen::Vector3d>& out);
    /// True if an update may have removed cells (the map is at its max_cells
    /// limit, where SemanticMap::update prunes): changes outside the dirty set.
    bool mayHavePruned() const;
    /// True if the map cells are the voxels floor(coordinate / resolution)
    /// (the map origin lies on that lattice, as startCentredBounds() puts it).
    bool latticeAligned() const { return aligned_; }

    /// SemanticMap::getNumCells(), the count hesfm_benchmark reports.
    std::size_t numCells() const;

    const MapBounds& bounds() const { return bounds_; }
    const MapperSettings& settings() const { return settings_; }
    int numFrames() const { return num_frames_; }

    /// Convert a frame to mapper points (hesfm_benchmark buildPoints).
    static void buildPoints(const MapperFrame& frame, const std::set<int>& traversable,
                            std::vector<hesfm::SemanticPoint>& points, hesfm::Vector3d& origin);

private:
    /// One map cell of the last snapshot, for the sums over all cells.
    struct CellRecord {
        uint64_t packed = 0;  ///< the view key as one number: the sort key
        long long mapper_updates = 0;  ///< CellState::observation_count
        hesfm::HelixCell cell;
    };

    MapperSettings settings_;
    MapBounds bounds_;
    std::unique_ptr<hesfm::HESFMPipeline> pipeline_;
    std::set<int> traversable_;
    std::vector<hesfm::SemanticPoint> points_;
    std::vector<hesfm::GaussianPrimitive> last_primitives_;
    std::size_t processed_ = 0;
    int num_frames_ = 0;
    /// Frames that updated each cell, keyed like the map view.
    std::unordered_map<MapSnapshot::Key, uint16_t, MapSnapshot::KeyHash> frame_counts_;
    /// View bins that saw each cell, keyed like the map view.
    std::unordered_map<MapSnapshot::Key, uint32_t, MapSnapshot::KeyHash> view_masks_;
    /// Centres of the cells changed since the last takeChangedCells().
    std::vector<Eigen::Vector3d> changed_cells_;

    // The last snapshot: its cells in sorted key order, the keys changed
    // since then, and the two numbers that mark the copy it went to.
    std::vector<CellRecord> records_;
    std::unordered_set<MapSnapshot::Key, MapSnapshot::KeyHash> changed_keys_;
    /// The surface map of MapperSettings::light_map.
    struct LightCell {
        int8_t cls = -1;
        int votes = 0;        ///< majority vote (Boyer and Moore)
        uint16_t frames = 0;
        int last_frame = 0;
        uint32_t view_mask = 0;
    };
    hesfm::HelixVoxelBlocks<LightCell, 3> light_;
    std::vector<MapSnapshot::Key> light_keys_;  ///< its cells
    void insertLight(const MapperFrame& frame);
    void snapshotLight(MapSnapshot& out);

    uint64_t id_ = 0;
    uint64_t snapshot_calls_ = 0;
    bool aligned_ = false;  ///< without it every snapshot is built anew
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_MAPPER_ADAPTER_H
