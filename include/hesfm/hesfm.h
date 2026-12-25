/**
 * @file hesfm.h
 * @brief Main header file for HESFM (Hierarchical Evidential Semantic-Functional Mapping)
 * @author Anonymous Authors
 * @date 2026
 * 
 * @mainpage HESFM: Hierarchical Evidential Semantic-Functional Mapping
 */

#ifndef HESFM_HESFM_H_
#define HESFM_HESFM_H_

// Version information
#define HESFM_VERSION_MAJOR 1
#define HESFM_VERSION_MINOR 0
#define HESFM_VERSION_PATCH 0
#define HESFM_VERSION_STRING "1.0.0"

// Core headers
#include "hesfm/types.h"
#include "hesfm/config.h"

// Processing modules
#include "hesfm/uncertainty.h"
#include "hesfm/gaussian_primitives.h"
#include "hesfm/adaptive_kernel.h"

// Map representation
#include "hesfm/semantic_map.h"

// Functional layer + affordance corridors
#include "hesfm/functional.h"
#include "hesfm/corridor.h"

// Exploration
#include "hesfm/exploration.h"

namespace hesfm {

/**
 * @brief Get HESFM version string
 */
inline std::string getVersionString() {
    return HESFM_VERSION_STRING;
}

/**
 * @brief Get HESFM version as tuple
 */
inline std::tuple<int, int, int> getVersion() {
    return {HESFM_VERSION_MAJOR, HESFM_VERSION_MINOR, HESFM_VERSION_PATCH};
}

/**
 * @brief HESFM Pipeline - Convenience wrapper for full processing pipeline
 * 
 * Encapsulates all processing stages in a single class for ease of use.
 * For more control, use individual components directly.
 */
class HESFMPipeline {
public:
    /**
     * @brief Constructor with configuration
     */
    explicit HESFMPipeline(const HESFMConfig& config = HESFMConfig())
        : config_(config),
          uncertainty_decomposer_(config.uncertainty),
          primitive_builder_(config.primitive),
          kernel_(config.kernel),
          semantic_map_(config.map),
          corridor_extractor_(config.corridor),
          exploration_planner_(config.exploration) {
        uncertainty_decomposer_.setSensorModel(config.processing.sensor_model);
        // Plumb the functional-layer configuration into the map.
        // A later setTraversableClasses() call intentionally overrides only the
        // traversable set, keeping it in sync with the deployment's class remap.
        semantic_map_.setFunctionalConfig(config.functional);
    }
    
    /**
     * @brief Process semantic point cloud and update map
     * 
     * MapConfig::evidence chooses what feeds the map. "points" (HESFM) spreads every point with
     * the range-following kernel of SemanticMap::integratePoints(). "primitives" and "both" first
     * 1. decompose the uncertainty,
     * 2. build Gaussian primitives - class-partitioned K-Means++ with conflict-driven splitting
     *    (PrimitiveConfig::class_partitioned, ::split_on_conflict); both happen inside
     *    buildPrimitives() / updatePrimitives(), where cluster membership is still known,
     * 3. and spread the primitives with the adaptive kernel.
     * Corridors follow the primitives, so CorridorConfig::enable also builds them, and so does showPrimitives().
     * 
     * @param points Semantic points from segmentation
     * @param sensor_origin Sensor position
     * @return Number of primitives generated (0 when none are built)
     */
    int process(std::vector<SemanticPoint>& points, const Vector3d& sensor_origin) {
        const std::string& evidence = config_.map.evidence;
        if (evidence != "primitives") {
            semantic_map_.integratePoints(points, sensor_origin,
                                          config_.kernel.use_paper_sparse_kernel);
        }
        if (evidence == "points" && !config_.corridor.enable && !shows_primitives_) {
            last_primitives_.clear();
            ++processed_cloud_count_;
            return 0;
        }

        // Step 1: Compute uncertainties
        uncertainty_decomposer_.processPointCloud(points, sensor_origin);

        // Step 2: Build or incrementally update primitives for this frame.
        // We keep the output frame-local so map integration stays additive.
        // Conflict-driven splitting (delta_max) is applied
        // by the builder itself: a cluster that straddles a class boundary
        // becomes one primitive per class instead of being discarded.
        if (shouldRebuildPrimitives()) {
            last_primitives_ = primitive_builder_.buildPrimitives(points);
        } else {
            last_primitives_ = primitive_builder_.updatePrimitives(
                last_primitives_,
                points,
                config_.primitive.incremental_max_distance);
        }

        // Step 2b: Derive primitive-level functional attributes
        // with the same configuration the map uses; f_trav steers the
        // tractography-style corridor extraction.
        const FunctionalLayer& fl = semantic_map_.getFunctionalLayer();
        for (auto& g : last_primitives_) {
            g.functional = fl.compute(g.class_probabilities, g.uncertainty, g.conflict);
        }

        // Step 3: Update map
        if (evidence != "points") semantic_map_.update(last_primitives_, kernel_);
        ++processed_cloud_count_;

        return static_cast<int>(last_primitives_.size());
    }

    /// Builds primitives and point uncertainties for outputs that show them, also when points feed the map.
    void showPrimitives(bool yes) { shows_primitives_ = yes; }

    /**
     * @brief Trace affordance corridors from a seed pose.
     *
     * Streamlines are integrated along the FA- and traversability-weighted
     * principal axes of the latest primitives until a
     * stopping rule applies. With a zero heading, both local directions are traced.
     */
    std::vector<Corridor> extractCorridors(
        const Vector3d& seed,
        const Vector3d& heading = Vector3d::Zero()) const {
        return corridor_extractor_.extract(last_primitives_, {seed}, {heading});
    }

    /**
     * @brief Return primitives from the most recent process() call (no recompute)
     */
    const std::vector<GaussianPrimitive>& getLastPrimitives() const {
        return last_primitives_;
    }
    
    /**
     * @brief Get exploration goals
     */
    std::vector<ExplorationGoal> getExplorationGoals(
        const Vector3d& robot_position,
        const Quaterniond& robot_orientation = Quaterniond::Identity()) {
        return exploration_planner_.computeGoals(semantic_map_, robot_position, robot_orientation);
    }
    
    /**
     * @brief Generate 2D costmap for navigation
     */
    std::vector<int8_t> getCostmap(int& width, int& height) {
        return semantic_map_.generateCostmap(
            config_.navigation.costmap_height_min,
            config_.navigation.costmap_height_max,
            width, height);
    }
    
    /**
     * @brief Query semantic class at position
     */
    int getClass(const Vector3d& position) const {
        return semantic_map_.getClass(position);
    }
    
    /**
     * @brief Query if position is traversable
     */
    bool isTraversable(const Vector3d& position) const {
        return semantic_map_.isTraversable(position);
    }
    
    /**
     * @brief Reset map
     */
    void reset() {
        semantic_map_.reset();
        uncertainty_decomposer_.resetTemporalHistory();
        last_primitives_.clear();
        processed_cloud_count_ = 0;
    }
    
    // Accessors for individual components
    UncertaintyDecomposer& getUncertaintyDecomposer() { return uncertainty_decomposer_; }
    GaussianPrimitiveBuilder& getPrimitiveBuilder() { return primitive_builder_; }
    AdaptiveKernel& getKernel() { return kernel_; }
    SemanticMap& getMap() { return semantic_map_; }
    CorridorExtractor& getCorridorExtractor() { return corridor_extractor_; }
    ExplorationPlanner& getExplorationPlanner() { return exploration_planner_; }
    
    const HESFMConfig& getConfig() const { return config_; }

private:
    bool shouldRebuildPrimitives() const {
        if (!config_.primitive.use_incremental_updates || last_primitives_.empty()) {
            return true;
        }

        return config_.primitive.full_rebuild_interval > 0 &&
               processed_cloud_count_ > 0 &&
               processed_cloud_count_ % static_cast<size_t>(config_.primitive.full_rebuild_interval) == 0;
    }

    HESFMConfig config_;
    UncertaintyDecomposer uncertainty_decomposer_;
    GaussianPrimitiveBuilder primitive_builder_;
    AdaptiveKernel kernel_;
    SemanticMap semantic_map_;
    CorridorExtractor corridor_extractor_;
    ExplorationPlanner exploration_planner_;
    std::vector<GaussianPrimitive> last_primitives_;
    size_t processed_cloud_count_ = 0;
    bool shows_primitives_ = false;
};

} // namespace hesfm

#endif // HESFM_HESFM_H_
