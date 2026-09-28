/**
 * @file gaussian_primitives.h
 * @brief Hierarchical Gaussian primitive construction for HESFM
 * @author Anonymous Authors
 * @date 2026
 * 
 * Implements the hierarchical aggregation of semantic points into
 * Gaussian primitives using:
 * - Uncertainty-weighted K-means++ clustering
 * - Dempster-Shafer Theory (DST) fusion for semantic aggregation
 * - Conflict-aware primitive refinement
 */

#ifndef HESFM_GAUSSIAN_PRIMITIVES_H_
#define HESFM_GAUSSIAN_PRIMITIVES_H_

#include "hesfm/types.h"
#include "hesfm/config.h"
#include <memory>
#include <random>

namespace hesfm {

/**
 * @brief Gaussian primitive construction module
 * 
 * Aggregates point-level semantics into compact Gaussian primitives
 * for efficient map updates.
 * 
 * @code
 * PrimitiveConfig config;
 * config.target_primitives = 128;
 * 
 * GaussianPrimitiveBuilder builder(config);
 * 
 * std::vector<SemanticPoint> points = ...;
 * auto primitives = builder.buildPrimitives(points);
 * @endcode
 */
class GaussianPrimitiveBuilder {
public:
    // =========================================================================
    // Constructors
    // =========================================================================
    
    /**
     * @brief Default constructor
     */
    GaussianPrimitiveBuilder();
    
    /**
     * @brief Constructor with configuration
     */
    explicit GaussianPrimitiveBuilder(const PrimitiveConfig& config);
    
    /**
     * @brief Destructor
     */
    ~GaussianPrimitiveBuilder() = default;
    
    // =========================================================================
    // Main Building Interface
    // =========================================================================
    
    /**
     * @brief Build Gaussian primitives from semantic points
     * 
     * Pipeline:
     * 1. Uncertainty-weighted K-means++ clustering - class-partitioned when
     *    PrimitiveConfig::class_partitioned is set (the default), otherwise a
     *    single spatial K-Means over the whole cloud
     * 2. Compute centroid and covariance for each cluster
     * 3. DST fusion for semantic aggregation
     * 4. Conflict-driven splitting: a cluster whose conflict reaches
     *    conflict_threshold is split per class rather than dropped
     *    (PrimitiveConfig::split_on_conflict)
     * 
     * @param points Input semantic points with uncertainties
     * @return Vector of Gaussian primitives
     */
    std::vector<GaussianPrimitive> buildPrimitives(const std::vector<SemanticPoint>& points);
    
    /**
     * @brief Build primitives with automatic cluster count
     * 
     * Determines optimal number of clusters based on point distribution
     * 
     * @param points Input points
     * @param min_primitives Minimum number of primitives
     * @param max_primitives Maximum number of primitives
     * @return Vector of primitives
     */
    std::vector<GaussianPrimitive> buildPrimitivesAuto(
        const std::vector<SemanticPoint>& points,
        int min_primitives = 16,
        int max_primitives = 256);
    
    // =========================================================================
    // Incremental Updates
    // =========================================================================
    
    /**
     * @brief Update existing primitives with new observations
     * 
     * Reuses existing primitives as spatial seeds for the new frame and
     * returns a fresh primitive set for the latest observations.
     *
     * This keeps the map update additive per frame while avoiding a full
     * K-means rebuild on every cloud.
     * 
     * @param primitives Existing primitives to update
     * @param new_points New semantic points
     * @param max_distance Maximum association distance
     * @return Updated per-frame primitives
     */
    std::vector<GaussianPrimitive> updatePrimitives(
        const std::vector<GaussianPrimitive>& primitives,
        const std::vector<SemanticPoint>& new_points,
        double max_distance = 0.5);
    
    /**
     * @brief Merge two primitives
     * 
     * @param prim1 First primitive
     * @param prim2 Second primitive
     * @return Merged primitive
     */
    GaussianPrimitive mergePrimitives(const GaussianPrimitive& prim1,
                                       const GaussianPrimitive& prim2);
    
    /**
     * @brief Split a primitive with high conflict
     * 
     * @param primitive Primitive to split
     * @param points Points belonging to this primitive
     * @param num_splits Number of sub-primitives
     * @return Split primitives
     */
    std::vector<GaussianPrimitive> splitPrimitive(
        const GaussianPrimitive& primitive,
        const std::vector<SemanticPoint>& points,
        int num_splits = 2);
    
    // =========================================================================
    // Dempster-Shafer Fusion
    // =========================================================================
    
    /**
     * @brief Fuse two belief distributions using Dempster's rule
     * 
     * Combined belief: m_12(A) = [Σ_{B∩C=A} m1(B)*m2(C)] / (1 - K)
     * Conflict: K = Σ_{B∩C=∅} m1(B)*m2(C)
     * 
     * @param belief1 First belief mass function
     * @param belief2 Second belief mass function
     * @param uncertainty1 First source uncertainty (used as mass on Θ)
     * @param uncertainty2 Second source uncertainty
     * @param[out] conflict Computed conflict value
     * @return Fused belief distribution
     */
    std::vector<double> dstFusion(const std::vector<double>& belief1,
                                   const std::vector<double>& belief2,
                                   double uncertainty1,
                                   double uncertainty2,
                                   double& conflict);
    
    /**
     * @brief Fuse multiple belief distributions
     * 
     * @param beliefs Vector of belief distributions
     * @param uncertainties Vector of uncertainties
     * @param[out] total_conflict Maximum pairwise conflict
     * @return Fused belief distribution
     */
    std::vector<double> dstFusionMultiple(
        const std::vector<std::vector<double>>& beliefs,
        const std::vector<double>& uncertainties,
        double& total_conflict);
    
    // =========================================================================
    // Clustering Methods
    // =========================================================================
    
    /**
     * @brief Uncertainty-weighted K-means++ initialization
     * 
     * Selects initial centroids with probability proportional to
     * squared distance weighted by inverse uncertainty.
     * 
     * @param points Input points
     * @param k Number of clusters
     * @return Initial centroid positions
     */
    std::vector<Vector3d> kmeansppInit(const std::vector<SemanticPoint>& points, int k);
    
    /**
     * @brief Run uncertainty-weighted K-means clustering
     * 
     * @param points Input points
     * @param k Number of clusters
     * @param[out] centroids Final centroid positions
     * @return Cluster assignments for each point
     */
    std::vector<int> uncertaintyWeightedKMeans(
        const std::vector<SemanticPoint>& points,
        int k,
        std::vector<Vector3d>& centroids);

    /**
     * @brief K-means++ initialization restricted to an index subset
     *
     * @param points  Full point set
     * @param indices Subset to cluster
     * @param k       Number of clusters
     * @return Initial centroid positions
     */
    std::vector<Vector3d> kmeansppInit(const std::vector<SemanticPoint>& points,
                                       const std::vector<int>& indices,
                                       int k);

    /**
     * @brief Uncertainty-weighted K-means restricted to an index subset
     *
     * @param points  Full point set
     * @param indices Subset to cluster
     * @param k       Number of clusters
     * @param[out] centroids Final centroid positions
     * @return Cluster assignment per entry of @p indices (parallel to it)
     */
    std::vector<int> uncertaintyWeightedKMeans(
        const std::vector<SemanticPoint>& points,
        const std::vector<int>& indices,
        int k,
        std::vector<Vector3d>& centroids);
    
    // =========================================================================
    // Adaptive Merge/Split
    // =========================================================================

    /**
     * @brief Refine a set of primitives by merging nearby same-class
     *        primitives and splitting high-conflict ones.
     *
     * @param primitives     Input primitives
     * @param points         Original points (needed for splitting)
     * @param merge_distance Euclidean threshold for merge candidates
     * @return Refined primitives
     */
    std::vector<GaussianPrimitive> refinePrimitives(
        const std::vector<GaussianPrimitive>& primitives,
        const std::vector<SemanticPoint>& points,
        double merge_distance = 0.3);

    // =========================================================================
    // Utility Methods
    // =========================================================================

    /**
     * @brief Compute maximum covariance trace (for length scale normalization)
     */
    double computeMaxTrace(const std::vector<GaussianPrimitive>& primitives) const;
    
    /**
     * @brief Filter primitives by conflict threshold
     */
    std::vector<GaussianPrimitive> filterByConflict(
        const std::vector<GaussianPrimitive>& primitives,
        double threshold) const;
    
    /**
     * @brief Compute statistics about primitives
     */
    void computeStatistics(const std::vector<GaussianPrimitive>& primitives,
                           double& mean_points,
                           double& mean_uncertainty,
                           double& mean_conflict) const;
    
    // =========================================================================
    // Configuration
    // =========================================================================
    
    const PrimitiveConfig& getConfig() const { return config_; }

    /**
     * @brief Replace the configuration.
     *
     * Re-seeds the K-Means++ RNG only when PrimitiveConfig::random_seed
     * actually changes, so repeatedly re-configuring the builder (e.g. to
     * retarget the cluster budget) does not restart the random stream.
     */
    void setConfig(const PrimitiveConfig& config) {
        const long long previous = config_.random_seed;
        config_ = config;
        if (config_.random_seed != previous) applySeedFromConfig();
    }

    /**
     * @brief Seed the K-Means++ RNG.
     *
     * Two builders with the same seed, the same configuration and the same
     * input produce byte-identical primitives, and a whole benchmark run
     * reproduces metric for metric. Without it the initial centroids come
     * from std::random_device: two RELLIS-3D seq 00004 runs that differ only
     * in the seed measured mIoU 0.270 vs 0.262 (water IoU 0.297 vs 0.249).
     */
    void setSeed(uint64_t seed) {
        rng_.seed(static_cast<std::mt19937::result_type>(seed));
        config_.random_seed = static_cast<long long>(seed);
    }

private:
    PrimitiveConfig config_;
    std::mt19937 rng_;
    uint32_t next_primitive_id_ = 0;

    /// Apply config_.random_seed: >= 0 seeds deterministically, < 0 draws a
    /// fresh nondeterministic seed from std::random_device.
    void applySeedFromConfig();

    /**
     * @brief Spatial K-Means++ over an index subset of @p points.
     *
     * @param indices Subset of point indices to cluster (may be all of them)
     * @param k       Requested cluster count
     * @return One bucket of point indices per non-empty cluster
     */
    std::vector<std::vector<int>> clusterSubset(
        const std::vector<SemanticPoint>& points,
        const std::vector<int>& indices,
        int k);

    /**
     * @brief Turn one cluster into primitives, splitting on conflict.
     *
     * Appends to @p out either the cluster's primitive (conflict below
     * PrimitiveConfig::conflict_threshold), or - when
     * PrimitiveConfig::split_on_conflict is set - one primitive per member
     * class, falling back to a 2-means split along the principal axis when a
     * single class is responsible for the conflict. With split_on_conflict
     * false the conflicted cluster is dropped, which is the legacy behaviour.
     */
    void emitCluster(const std::vector<SemanticPoint>& points,
                     const std::vector<int>& indices,
                     int depth,
                     std::vector<GaussianPrimitive>& out);

    /**
     * @brief Partition cluster indices by SemanticPoint::semantic_class.
     * @return One bucket per class present, ordered by class id
     */
    std::vector<std::vector<int>> partitionByClass(
        const std::vector<SemanticPoint>& points,
        const std::vector<int>& indices) const;

    /**
     * @brief 2-means along the cluster's principal axis (deterministic).
     *
     * Used when a high-conflict cluster carries a single predicted class, so
     * a class partition would not separate anything.
     */
    std::vector<std::vector<int>> splitAlongPrincipalAxis(
        const std::vector<SemanticPoint>& points,
        const std::vector<int>& indices) const;

    /**
     * @brief Subdivide a cluster until no part exceeds PrimitiveConfig::max_extent.
     *
     * Repeated principal-axis halving. Returns @p indices unchanged when the
     * cap is disabled (max_extent <= 0) or already satisfied.
     */
    std::vector<std::vector<int>> enforceExtent(
        const std::vector<SemanticPoint>& points,
        const std::vector<int>& indices) const;

    /**
     * @brief Cluster budget for one class.
     *
     * @param n_class    points of this class
     * @param n_total    points in the frame
     * @param vol_class  occupied voxels of this class (0 when unused)
     * @param vol_total  occupied voxels over all classes (0 when unused)
     * @return Number of K-Means clusters to give the class, at least 1
     */
    int classBudget(size_t n_class, size_t n_total,
                    size_t vol_class, size_t vol_total) const;

    /// Largest principal standard deviation of a cluster, in metres.
    double clusterExtent(const std::vector<SemanticPoint>& points,
                         const std::vector<int>& indices) const;
    
    /**
     * @brief Compute primitive from cluster of points
     */
    GaussianPrimitive computePrimitive(const std::vector<SemanticPoint>& points,
                                        const std::vector<int>& indices);
    
    /**
     * @brief Compute weighted centroid
     */
    Vector3d computeWeightedCentroid(const std::vector<SemanticPoint>& points,
                                      const std::vector<int>& indices,
                                      const std::vector<double>& weights);
    
    /**
     * @brief Compute weighted covariance
     */
    Matrix3d computeWeightedCovariance(const std::vector<SemanticPoint>& points,
                                        const std::vector<int>& indices,
                                        const std::vector<double>& weights,
                                        const Vector3d& centroid);
    
    /**
     * @brief Compute point weights (inverse uncertainty)
     */
    std::vector<double> computePointWeights(const std::vector<SemanticPoint>& points,
                                             const std::vector<int>& indices);
    
    /**
     * @brief Get next primitive ID
     */
    uint32_t getNextPrimitiveId() { return next_primitive_id_++; }
};

} // namespace hesfm

#endif // HESFM_GAUSSIAN_PRIMITIVES_H_
