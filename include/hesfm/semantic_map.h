/**
 * @file semantic_map.h
 * @brief Voxel map of evidential opinions with functional attributes
 * @author Anonymous Authors
 * @date 2026
 *
 * A cell keeps the kernel-weighted sums of the belief masses b_n and vacuities u_n of the points
 * around it, so its state is the mean opinion
 *
 *   b(x) = sum_n k_n(x) b_n / W(x),   u(x) = sum_n k_n(x) u_n / W(x),   W(x) = sum_n k_n(x),
 *
 * with sum_c b^c + u = 1. The label is the largest belief, the conflict is the belief in the other
 * classes, and the functional attributes are beliefs of class sets (functional.h).
 * With MapConfig::view_correlation below 1 the vacuity falls with the number of views, and with
 * MapConfig::base_rate "shape" the map itself says what an unknown share of a cell most likely is.
 * MapConfig::fusion also offers Dirichlet counts and clamped log-odds, and MapConfig::evidence the
 * Gaussian primitives of E2-BKI, for comparison and for the HELIX experiments.
 */

#ifndef HESFM_SEMANTIC_MAP_H_
#define HESFM_SEMANTIC_MAP_H_

#include "hesfm/types.h"
#include "hesfm/config.h"
#include "hesfm/adaptive_kernel.h"
#include "hesfm/functional.h"
#include <array>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace hesfm {

/**
 * @brief Semantic map with voxel grid storage
 *
 * @code
 * MapConfig config;
 * config.resolution = 0.05;
 * config.fusion = "opinion";
 *
 * SemanticMap map(config);
 * map.integratePoints(points, sensor_origin);   // one frame
 *
 * auto state = map.query(position);
 * int cls = map.getClass(position);
 * @endcode
 */
class SemanticMap {
public:
    // =========================================================================
    // Constructors
    // =========================================================================
    
    /**
     * @brief Default constructor
     */
    SemanticMap();
    
    /**
     * @brief Constructor with configuration
     */
    explicit SemanticMap(const MapConfig& config);
    
    /**
     * @brief Destructor
     */
    ~SemanticMap() = default;
    
    // =========================================================================
    // Map Updates
    // =========================================================================
    
    /**
     * @brief Update map with Gaussian primitives
     * 
     * For each cell in the influence region of each primitive:
     * h_{t+1} = h_t + k̃(x, G) · w(U) · l^{score}(G)
     * 
     * @param primitives Vector of Gaussian primitives
     * @param kernel Adaptive kernel for computing influence
     */
    void update(const std::vector<GaussianPrimitive>& primitives,
                const AdaptiveKernel& kernel);
    
    /**
     * @brief Update map with primitives and custom max_trace
     */
    void update(const std::vector<GaussianPrimitive>& primitives,
                const AdaptiveKernel& kernel,
                double max_trace);
    
    /**
     * @brief Update single cell with observation
     * 
     * @param position Cell position
     * @param class_probs Class probability observation
     * @param weight Observation weight
     */
    void updateCell(const Vector3d& position,
                    const std::vector<double>& class_probs,
                    double weight = 1.0);
    
    /**
     * @brief Apply temporal decay to map
     * 
     * Reduces confidence of cells not recently observed
     * 
     * @param decay_rate Rate of decay (0 = no decay, 1 = full reset)
     * @param current_time Current timestamp
     * @param max_age Maximum age before decay starts
     */
    void applyTemporalDecay(double decay_rate, double current_time, double max_age);

    /**
     * @brief Recompute the functional attributes, doorway state and navigation
     *        cost of every observed cell from the current evidential state and
     *        local geometry.
     *
     * update() already does this for the cells it touches; this is for the
     * cases where nothing was inserted but the derivation changed — after
     * setFunctionalConfig(), after load(), or before a publisher reads
     * MapCell::door_state on a map it did not just update. Unlike update() it
     * visits every cell, so it is O(cells) and not meant for the per-frame path.
     * Dynamic-object bookkeeping is deliberately left alone: re-running it
     * would invent class transitions that never happened.
     *
     * @return number of cells recomputed.
     */
    size_t refreshFunctionalState();
    
    // =========================================================================
    // Map Queries
    // =========================================================================
    
    /**
     * @brief Query semantic state at position
     * @return Optional state if cell exists
     */
    std::optional<SemanticState> query(const Vector3d& position) const;
    
    /**
     * @brief Get predicted class at position
     * @return Class index or -1 if not observed
     */
    int getClass(const Vector3d& position) const;
    
    /**
     * @brief Get class probabilities at position
     */
    VectorXd getProbabilities(const Vector3d& position) const;
    
    /**
     * @brief Get confidence at position
     */
    double getConfidence(const Vector3d& position) const;

    /// Confidence of the label of a cell of this map, b + a u with the base rate a (MapConfig::base_rate)
    double getConfidence(const MapCell& cell) const;

    /// Navigation risk of a cell of this map, 1 - Bel(traversable) - a u, and 1 for a closed door
    double getRisk(const MapCell& cell) const;
    
    /**
     * @brief Get uncertainty at position (1 - confidence)
     */
    double getUncertainty(const Vector3d& position) const;
    
    /**
     * @brief Check if position is traversable
     */
    bool isTraversable(const Vector3d& position) const;
    
    /**
     * @brief Check if position is occupied by obstacle
     */
    bool isObstacle(const Vector3d& position) const;
    
    /**
     * @brief Get map cell at position
     */
    std::optional<MapCell> getCell(const Vector3d& position) const;
    
    /**
     * @brief Get all observed cells (full copy — expensive at large map sizes)
     */
    std::vector<MapCell> getOccupiedCells() const;

    /**
     * @brief Call visit(const MapCell&) on the cell at a position, without
     *        the copy of getCell(). The visitor must not call the map.
     *        With a learned base rate (MapConfig::base_rate) nav_cost is the
     *        cost at the last visit of a frame. getCell() gives the present one.
     * @return false if the map has no cell there
     */
    template <class Visitor>
    bool visitCell(const Vector3d& position, Visitor&& visit) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto it = cells_.find(positionToHash(position));
        if (it == cells_.end()) {
            return false;
        }
        visit(it->second);
        return true;
    }

    /**
     * @brief Call visit(const MapCell&) on every observed cell, in no
     *        particular order, without the copies of getOccupiedCells().
     *        The visitor must not call the map. nav_cost as in visitCell().
     */
    template <class Visitor>
    void visitCells(Visitor&& visit) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        for (const auto& entry : cells_) {
            if (entry.second.state.observation_count > 0) {
                visit(entry.second);
            }
        }
    }

    /**
     * @brief Lightweight publish view: position, predicted class, confidence
     * plus the evidential summary (vacuity, conflict, nav_cost).
     * ~32 bytes vs ~250 bytes for MapCell — used by the publish timer.
     */
    struct CellView {
        float x, y, z;
        int8_t  pred_class;
        float   confidence;
        float  vacuity;    // DST vacuity kappa(x)
        float  conflict;   // DST conflict delta(x)
        ConflictSources sources;  // the conflict by source
        float  trav;       // f_trav, the traversability
        float  obs;        // f_obs,  the obstacle risk
        int8_t nav_cost;   // -1 unknown, 0 free .. 100 lethal
        int8_t shape;      // of the surface: 3 x slope step + (0 line, 1 plane, 2 volume), 18 none, -1 not kept
        bool   measured;   // a point lies inside the cell
        float  weight;     // effective number of points that told the cell (sum of kernel weights)
    };

    /**
     * @brief Integrate one frame of points through the range-following kernel (MapConfig::reach_*).
     *
     * Points of one cell leave together from their mean position, reach further the farther they
     * were measured, and update every cell they reach once. A point carries the evidence of an
     * evidential head (SemanticPoint::evidence), or only its label and vacuity. A point without any
     * evidence, which no camera sees, adds to the weight of a cell but never to its label.
     * The result does not depend on the number of OpenMP threads.
     *
     * @param sensor_origin Sensor position in the map frame, from which ranges are measured
     * @param quintic       Compact quintic kernel; false = the trigonometric kernel of S-BKI
     */
    void integratePoints(const std::vector<SemanticPoint>& points, const Vector3d& sensor_origin,
                         bool quintic = true);

    /**
     * @brief Snapshot of the cells above MapConfig::occupied_weight as lightweight views.
     * Called once per publish tick — avoids copying log_odds vectors.
     */
    std::vector<CellView> getCellViews() const;

    /**
     * @brief Return only cells modified since last call, then clear the dirty set.
     * Enables incremental map publishing — only updated voxels are retransmitted.
     * With a learned base rate, confidence and cost of the other cells change a
     * little as well, so a reader of these two values needs getCellViews().
     */
    std::vector<CellView> popDirtyViews();
    
    /**
     * @brief Get cells within bounding box
     */
    std::vector<MapCell> getCellsInBBox(const Vector3d& min_pt,
                                         const Vector3d& max_pt) const;
    
    /**
     * @brief Get cells of a specific class
     */
    std::vector<MapCell> getCellsByClass(int semantic_class,
                                          double min_confidence = 0.5) const;
    
    // =========================================================================
    // Navigation Interface
    // =========================================================================
    
    /**
     * @brief Generate 2D occupancy grid costmap
     * 
     * Projects 3D semantic map to 2D within height range
     * 
     * @param height_min Minimum height to consider
     * @param height_max Maximum height to consider
     * @param[out] width Costmap width
     * @param[out] height Costmap height
     * @return Costmap data (row-major, values: -1=unknown, 0=free, 100=occupied)
     */
    std::vector<int8_t> generateCostmap(double height_min, double height_max,
                                         int& width, int& height) const;
    
    /**
     * @brief Generate costmap with custom parameters
     */
    std::vector<int8_t> generateCostmap(const NavigationConfig& nav_config,
                                         int& width, int& height) const;
    
    /**
     * @brief Get navigation cost at position
     * @return Cost value (-1=unknown, 0=free, 1-99=inflated, 100=lethal)
     */
    int8_t getNavigationCost(const Vector3d& position) const;
    
    /**
     * @brief Find nearest traversable position
     */
    std::optional<Vector3d> findNearestTraversable(const Vector3d& position,
                                                    double max_distance) const;
    
    // =========================================================================
    // Map Management
    // =========================================================================
    
    /**
     * @brief Reset entire map
     */
    void reset();
    
    /**
     * @brief Reset region of map
     */
    void resetRegion(const Vector3d& min_pt, const Vector3d& max_pt);
    
    /**
     * @brief Prune low-confidence cells
     */
    size_t pruneByConfidence(double min_confidence);
    
    /**
     * @brief Prune cells with few observations
     */
    size_t pruneByObservationCount(int min_observations);
    
    // =========================================================================
    // Map I/O
    // =========================================================================
    
    /**
     * @brief Version of the on-disk map format that save() writes.
     *
     * Version 1 is an unversioned file (no `version:` key): it stored only
     * position, argmax class, confidence and observation count, so a reload
     * could not reproduce the log-odds vector, the evidential state, the
     * functional attributes, the surface normal or the door state. Version 2
     * round-trips every field of MapCell and SemanticState, with doubles at
     * `max_digits10` significant digits. load() reads both.
     */
    static constexpr int kMapFormatVersion = 2;

    /**
     * @brief Save map to file
     *
     * Only `format == "yaml"` is implemented. SaveMap.srv additionally
     * advertises pcd/ply/bt/ot/msgpack; those are rejected with an explicit
     * message on stderr and return false, rather than quietly writing nothing.
     */
    bool save(const std::string& filepath, const std::string& format = "yaml") const;

    /**
     * @brief Load map from file
     *
     * Reads both format versions. A version-1 file still loads, with the fields
     * it cannot supply left at their defaults and a warning on stderr naming
     * every one of them. Returns false on a parse error, leaving the cells read
     * so far in place.
     */
    bool load(const std::string& filepath);

    /**
     * @brief Format version of the file most recently read by load().
     * @return 1 for a legacy unversioned file, kMapFormatVersion for a current
     *         one, 0 if no load has been attempted.
     */
    int getLoadedFormatVersion() const { return loaded_format_version_; }

    /**
     * @brief Export as point cloud
     */
    std::vector<std::tuple<Vector3d, int, double>> toPointCloud() const;
    
    // =========================================================================
    // Statistics
    // =========================================================================
    
    /**
     * @brief Get number of occupied cells
     */
    size_t getNumCells() const { return cells_.size(); }
    
    /**
     * @brief Get map coverage (fraction of volume observed)
     */
    double getCoverage() const;
    
    /**
     * @brief Get mean confidence across map
     */
    double getMeanConfidence() const;
    
    /**
     * @brief Get mean uncertainty across map
     */
    double getMeanUncertainty() const;
    
    /**
     * @brief Get class distribution
     */
    std::vector<int> getClassDistribution() const;
    
    /**
     * @brief Get memory usage in bytes
     */
    size_t getMemoryUsage() const;
    
    // =========================================================================
    // Configuration
    // =========================================================================
    
    const MapConfig& getConfig() const { return config_; }
    void setConfig(const MapConfig& config);
    
    /**
     * @brief Set traversable classes
     */
    void setTraversableClasses(const std::set<int>& classes) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        traversable_classes_ = classes;
        // Keep the functional layer's traversable set aligned with the map's,
        // so f_trav uses the deployment's class indices even when the
        // FunctionalConfig is otherwise left at defaults.
        functional_cfg_.traversable_classes = classes;
        functional_layer_.setConfig(functional_cfg_);
        doorway_reasoner_.setConfig(functional_cfg_);
        if (learnsBaseRate()) renewBaseRates();
    }

    /**
     * @brief Configure the functional layer used to derive the per-cell
     *        evidential cost. When functional.enable is false the
     *        map falls back to the legacy discrete class→cost logic.
     */
    void setFunctionalConfig(const FunctionalConfig& config) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        functional_cfg_ = config;
        functional_layer_.setConfig(config);
        doorway_reasoner_.setConfig(config);
        // The neighbourhood cache is keyed on plane_fit_radius, which may have
        // just changed.
        plane_offsets_.clear();
        plane_offsets_radius_ = -1.0;
        plane_offsets_res_ = -1.0;
        if (learnsBaseRate()) renewBaseRates();
    }

    const FunctionalConfig& getFunctionalConfig() const { return functional_cfg_; }

    /// Read access to the functional layer (e.g. to derive primitive-level
    /// functional attributes with the same configuration the map uses).
    const FunctionalLayer& getFunctionalLayer() const { return functional_layer_; }

private:
    MapConfig config_;
    std::set<int> traversable_classes_;

    /// Functional layer + its configuration (evidential costmap).
    FunctionalConfig functional_cfg_;
    FunctionalLayer functional_layer_;

    /// Door-state estimator sharing that configuration.
    DoorwayReasoner doorway_reasoner_;

    /// (dx,dy,dz) index offsets of the plane-fit neighbourhood — the cells of
    /// the sphere of radius functional.plane_fit_radius — rebuilt only when the
    /// resolution or that radius changes, so the sphere is not re-derived for
    /// every candidate cell. Guarded by the write lock, like the cells.
    std::vector<std::array<int, 3>> plane_offsets_;
    double plane_offsets_res_ = -1.0;
    double plane_offsets_radius_ = -1.0;
    
    /// Cell storage: hash -> MapCell
    std::unordered_map<size_t, MapCell> cells_;
    
    /// Mutex for thread safety
    mutable std::shared_mutex mutex_;
    
    /// Hashes of the cells that changed since the last popDirtyViews(). MapCell::dirty lets a cell in only once.
    std::vector<size_t> dirty_hashes_;

    /// Statistics
    size_t total_observations_ = 0;
    double last_update_time_ = 0.0;

    /// Format version of the file last passed to load() (0 = never loaded).
    int loaded_format_version_ = 0;
    
    // =========================================================================
    // Internal Methods
    // =========================================================================
    
    /**
     * @brief Convert position to hash key
     */
    size_t positionToHash(const Vector3d& position) const;

    /**
     * @brief Hash of a grid index triple — the same key positionToHash() and
     *        MapCell::getHash() produce, without the position round-trip.
     */
    static size_t hashFromIndex(int ix, int iy, int iz);

    /**
     * @brief True when the map derives n_z and the door state from its own
     *        geometry: the functional layer and the doorway flag are both on,
     *        the deployment is indoor, and at least one support or
     *        door class is configured. Evaluated once per update().
     */
    bool doorwayReasoningActive() const;

    /**
     * @brief Collect the measured hash-neighbours of @p cell inside
     *        functional.plane_fit_radius, as world positions.
     *
     * Pure hash lookups over the neighbourhood sphere — never a scan over the
     * cells. @p patch receives the cells the local plane is fitted to. For a
     * @p door these are only the cells with the label of a door, and @p wall
     * receives the cells of all other obstacle classes, so neither the wall nor
     * the floor can turn the plane of the leaf.
     *
     * Caller must hold the write lock and have called preparePlaneOffsets().
     */
    void gatherPlaneNeighbours(const MapCell& cell, bool door,
                               std::vector<Vector3d>& patch,
                               std::vector<Vector3d>& wall) const;

    /**
     * @brief Derive one cell's functional attributes, door state and navigation
     *        cost from its evidential state (shared by update() and
     *        refreshFunctionalState()).
     *
     * @param doorway_active     result of doorwayReasoningActive().
     * @param update_dynamic     also advance the dynamic-object bookkeeping
     *                           (true on a real observation only).
     * Caller must hold the write lock.
     */
    void finalizeCell(MapCell& cell, bool doorway_active, bool update_dynamic);

    /// First half of finalizeCell(): the probabilities, the vacuity and the label of the cell. It reads and
    /// writes this cell only, so different cells may be settled at the same time.
    void settleState(MapCell& cell, bool update_dynamic);

    /// Second half: functional attributes and cost. It reads the labels of the neighbours when
    /// @p doorway_active. integratePoints() settles all of them first, update() goes cell by cell,
    /// so there a door is judged by some labels of the last frame.
    void settleCost(MapCell& cell, bool doorway_active);

    /// Offsets of the plane-fit neighbourhood for the current resolution and radius.
    void preparePlaneOffsets();

    /// Number of independent views that the views of a cell are worth (MapConfig::view_correlation)
    double independentViews(const MapCell& cell) const;

    // Base rate from the map (MapConfig::base_rate): the cells with a measured point are counted by shape
    // and label while they are settled, and the shares are renewed after every change of the map.
    static constexpr int kShapes = 19;       ///< 6 slopes x 3 spreads of the points, and cells without a shape
    bool learnsBaseRate() const { return config_.base_rate != "uniform"; }
    bool keepsShapes() const { return config_.base_rate == "shape"; }  ///< without them all cells have one shape
    /// Shape of the surface at a cell, and its normal with z >= 0, which stays as it is where hasNormal() is false
    static int shapeOf(const MapCell& cell, Vector3d& normal);
    static bool hasNormal(int shape) { return shape < kShapes - 1 && shape % 3 != 0; }  ///< a plane or a volume
    int placeOf(const MapCell& cell, int shape) const;           ///< index of shape and label, -1 if told nothing
    static bool showsLabel(const MapCell& cell) { return cell.measured && cell.vacuity < 1.0; }  ///< measured, with a belief
    void recountLabels();
    void renewBaseRates();
    double confidenceOf(const MapCell& cell) const;
    double riskOf(const MapCell& cell) const;
    int8_t costOf(const MapCell& cell) const;
    CellView viewOf(const MapCell& cell) const;
    MapCell copyOf(const MapCell& cell) const;  ///< with the cost under the present base rate
    std::vector<int64_t> label_cells_;          ///< kShapes x K
    std::vector<double> base_rate_;             ///< kShapes x K, the share of every class for a shape
    std::vector<double> base_free_;             ///< kShapes, the share of the traversable classes together

    /// Evidence a cell holds for no class at all: the vacuity its observations reported ("opinion", "evidence"), or
    /// the constant prior K alpha0 that every further observation outweighs ("counts").
    double ignoranceOf(const MapCell& cell) const;

    /// Class evidence of a cell, started empty or recovered from the probabilities of a loaded map.
    void ensureBelief(MapCell& cell) const;

    /// Put a changed cell on the list of popDirtyViews(). Caller holds the write lock.
    void markDirty(size_t hash, MapCell& cell);

    /// Prune the least confident cells above MapConfig::max_cells. Caller holds the write lock.
    void enforceMaxCells();
    
    /**
     * @brief Convert position to grid indices
     */
    bool positionToIndex(const Vector3d& position, int& ix, int& iy, int& iz) const;
    
    /**
     * @brief Convert grid indices to position
     */
    Vector3d indexToPosition(int ix, int iy, int iz) const;
    
    /**
     * @brief Get or create cell at position
     */
    MapCell& getOrCreateCell(const Vector3d& position);
    
    /**
     * @brief Compute log-odds from probability
     */
    double probToLogOdds(double prob) const;
    
    /**
     * @brief Compute probability from log-odds
     */
    double logOddsToProb(double log_odds) const;
    
    /**
     * @brief Compute confidence weight for update
     */
    double computeConfidenceWeight(double uncertainty, double entropy) const;
    
    /**
     * @brief Clamp log-odds to valid range
     */
    double clampLogOdds(double log_odds) const;
};

} // namespace hesfm

#endif // HESFM_SEMANTIC_MAP_H_
