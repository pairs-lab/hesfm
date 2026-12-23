/**
 * @file test_primitives.cpp
 * @brief Unit tests for HESFM Gaussian primitives
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include <ros/ros.h>
#include "hesfm/gaussian_primitives.h"
#include "hesfm/types.h"
#include <cmath>
#include <limits>
#include <random>
#include <set>

using namespace hesfm;

class PrimitivesTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_.target_primitives = 32;
        config_.min_points_per_primitive = 5;
        config_.max_points_per_primitive = 100;
        config_.conflict_threshold = 0.3;
        config_.regularization = 0.001;
        config_.kmeans_max_iter = 50;
        
        builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);
    }
    
    std::vector<SemanticPoint> createCluster(
        const Eigen::Vector3d& center, 
        double spread, 
        int num_points,
        int semantic_class) {
        
        std::vector<SemanticPoint> points;
        for (int i = 0; i < num_points; ++i) {
            SemanticPoint p;
            p.position = center + Eigen::Vector3d(
                spread * (static_cast<double>(rand()) / RAND_MAX - 0.5),
                spread * (static_cast<double>(rand()) / RAND_MAX - 0.5),
                spread * (static_cast<double>(rand()) / RAND_MAX - 0.5));
            p.semantic_class = semantic_class;
            p.semantic_confidence = 0.8f;
            p.uncertainty_semantic = 0.2;
            p.uncertainty_total = 0.2;
            points.push_back(p);
        }
        return points;
    }
    
    PrimitiveConfig config_;
    std::unique_ptr<GaussianPrimitiveBuilder> builder_;
};

TEST_F(PrimitivesTest, SingleCluster) {
    auto points = createCluster(Eigen::Vector3d(1, 2, 0.5), 0.3, 50, 5);
    
    auto primitives = builder_->buildPrimitives(points);
    
    ASSERT_GE(primitives.size(), 1u);
    
    // Check centroid is near cluster center
    const auto& prim = primitives[0];
    EXPECT_NEAR(prim.centroid.x(), 1.0, 0.5);
    EXPECT_NEAR(prim.centroid.y(), 2.0, 0.5);
    EXPECT_NEAR(prim.centroid.z(), 0.5, 0.3);
    
    // Check semantic class
    EXPECT_EQ(prim.semantic_class, 5);
}

TEST_F(PrimitivesTest, MultipleClusters) {
    std::vector<SemanticPoint> points;
    
    // Create 3 distinct clusters
    auto c1 = createCluster(Eigen::Vector3d(0, 0, 0), 0.2, 30, 1);
    auto c2 = createCluster(Eigen::Vector3d(5, 0, 0), 0.2, 30, 5);
    auto c3 = createCluster(Eigen::Vector3d(0, 5, 0), 0.2, 30, 10);
    
    points.insert(points.end(), c1.begin(), c1.end());
    points.insert(points.end(), c2.begin(), c2.end());
    points.insert(points.end(), c3.begin(), c3.end());
    
    auto primitives = builder_->buildPrimitives(points);
    
    // Should have at least 3 primitives
    EXPECT_GE(primitives.size(), 3u);
}

TEST_F(PrimitivesTest, DSTFusion) {
    // Create two overlapping clusters with different classes
    auto c1 = createCluster(Eigen::Vector3d(0, 0, 0), 0.3, 30, 1);
    auto c2 = createCluster(Eigen::Vector3d(0.2, 0, 0), 0.3, 30, 5);
    
    std::vector<SemanticPoint> points;
    points.insert(points.end(), c1.begin(), c1.end());
    points.insert(points.end(), c2.begin(), c2.end());
    
    auto primitives = builder_->buildPrimitives(points);
    
    // Should still produce valid primitives
    EXPECT_GT(primitives.size(), 0u);
    
    // Check DST conflict is computed
    for (const auto& prim : primitives) {
        EXPECT_GE(prim.conflict, 0.0);
        EXPECT_LE(prim.conflict, 1.0);
    }
}

TEST_F(PrimitivesTest, CovarianceValid) {
    auto points = createCluster(Eigen::Vector3d(1, 1, 1), 0.5, 100, 3);
    
    auto primitives = builder_->buildPrimitives(points);
    ASSERT_GT(primitives.size(), 0u);
    
    for (const auto& prim : primitives) {
        // Covariance should be symmetric positive definite
        auto cov = prim.covariance;
        
        // Symmetric check
        EXPECT_NEAR(cov(0, 1), cov(1, 0), 1e-6);
        EXPECT_NEAR(cov(0, 2), cov(2, 0), 1e-6);
        EXPECT_NEAR(cov(1, 2), cov(2, 1), 1e-6);
        
        // Positive eigenvalues
        auto eigenvalues = prim.getEigenvalues();
        EXPECT_GT(eigenvalues(0), 0);
        EXPECT_GT(eigenvalues(1), 0);
        EXPECT_GT(eigenvalues(2), 0);
    }
}

TEST_F(PrimitivesTest, UncertaintyWeighting) {
    std::vector<SemanticPoint> points;
    
    // Create points with varying uncertainty
    for (int i = 0; i < 50; ++i) {
        SemanticPoint p;
        p.position = Eigen::Vector3d(
            static_cast<double>(rand()) / RAND_MAX,
            static_cast<double>(rand()) / RAND_MAX,
            0);
        p.semantic_class = 1;
        p.semantic_confidence = 0.8f;
        p.uncertainty_semantic = 0.2;
        p.uncertainty_total = static_cast<double>(i) / 50.0;  // 0 to 1
        points.push_back(p);
    }
    
    auto primitives = builder_->buildPrimitives(points);
    EXPECT_GT(primitives.size(), 0u);
    
    // Low uncertainty points should have more influence on centroid
    // (This is a qualitative test)
}

TEST_F(PrimitivesTest, IncrementalUpdate) {
    config_.target_primitives = 1;
    builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);

    auto initial_points = createCluster(Eigen::Vector3d(0, 0, 0), 0.3, 50, 1);
    auto primitives = builder_->buildPrimitives(initial_points);
    
    ASSERT_GT(primitives.size(), 0u);
    auto initial_centroid = primitives[0].centroid;
    auto initial_id = primitives[0].id;
    
    // Add more points slightly offset
    auto new_points = createCluster(Eigen::Vector3d(0.5, 0, 0), 0.3, 50, 1);
    
    // Incremental update should preserve the primitive identity while moving it
    auto updated = builder_->updatePrimitives(primitives, new_points, 1.0);
    
    // Centroid should have moved
    ASSERT_GT(updated.size(), 0u);
    EXPECT_EQ(updated[0].id, initial_id);
    EXPECT_GT((updated[0].centroid - initial_centroid).norm(), 0.01);
}

// =============================================================================
// Conflict-driven split (paper Sec. III-D, delta_max) vs the legacy drop
// =============================================================================

namespace {

/// Two slabs of equal size that meet at the plane x = 0, one class each, laid
/// out so that a single spatial cluster necessarily straddles the boundary.
std::vector<SemanticPoint> straddlingBoundary(int per_class,
                                              int class_a, int class_b) {
    std::vector<SemanticPoint> points;
    points.reserve(2 * per_class);
    for (int i = 0; i < 2 * per_class; ++i) {
        const bool left = (i < per_class);
        const int j = left ? i : i - per_class;
        SemanticPoint p;
        // Two thin slabs, |x| in [0.01, 0.10], y spread over 0.2 m.
        p.position = Eigen::Vector3d(
            (left ? -1.0 : 1.0) * (0.01 + 0.09 * j / static_cast<double>(per_class)),
            0.2 * j / static_cast<double>(per_class),
            0.0);
        p.semantic_class = left ? class_a : class_b;
        p.semantic_confidence = 0.95f;
        p.uncertainty_semantic = 0.05;
        p.uncertainty_total = 0.05;
        points.push_back(p);
    }
    return points;
}

int totalPoints(const std::vector<GaussianPrimitive>& prims) {
    int n = 0;
    for (const auto& p : prims) n += p.point_count;
    return n;
}

}  // namespace

TEST_F(PrimitivesTest, ConflictSplitKeepsBoundaryPoints) {
    // One cluster over a two-class boundary: the DST conflict is high, so the
    // legacy filter dropped it and the boundary never reached the map.
    config_.target_primitives = 1;
    config_.class_partitioned = false;   // force the straddling cluster
    config_.conflict_threshold = 0.3;
    config_.split_on_conflict = true;
    config_.random_seed = 7;
    builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);

    auto points = straddlingBoundary(40, 1, 5);
    auto primitives = builder_->buildPrimitives(points);

    // Split into one primitive per class, and nothing is lost.
    ASSERT_EQ(primitives.size(), 2u);
    EXPECT_EQ(totalPoints(primitives), static_cast<int>(points.size()));

    std::set<int> classes;
    for (const auto& prim : primitives) {
        classes.insert(prim.semantic_class);
        EXPECT_LT(prim.conflict, config_.conflict_threshold)
            << "a split child must be a low-conflict single-class primitive";
    }
    EXPECT_EQ(classes, (std::set<int>{1, 5}));
}

TEST_F(PrimitivesTest, ConflictSplitDisabledReproducesDrop) {
    // split_on_conflict = false is the paper's "w/o conflict-driven split"
    // ablation: the conflicted cluster is discarded, points and all.
    config_.target_primitives = 1;
    config_.class_partitioned = false;
    config_.conflict_threshold = 0.3;
    config_.split_on_conflict = false;
    config_.random_seed = 7;
    builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);

    auto points = straddlingBoundary(40, 1, 5);
    auto primitives = builder_->buildPrimitives(points);

    EXPECT_TRUE(primitives.empty())
        << "legacy behaviour drops the straddling cluster";
}

TEST_F(PrimitivesTest, SingleClassHighConflictSplitsSpatially) {
    // One class, but confidences low enough that the cluster trips
    // delta_max: a class partition separates nothing, so the builder must
    // fall back to the principal-axis 2-means and still keep every point.
    config_.target_primitives = 1;
    config_.class_partitioned = false;
    config_.conflict_threshold = 0.05;   // trivially exceeded
    config_.split_on_conflict = true;
    config_.max_split_depth = 1;
    config_.random_seed = 3;
    builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);

    auto points = createCluster(Eigen::Vector3d(0, 0, 0), 1.0, 60, 2);
    auto primitives = builder_->buildPrimitives(points);

    EXPECT_GE(primitives.size(), 2u);
    EXPECT_EQ(totalPoints(primitives), static_cast<int>(points.size()));
}

// =============================================================================
// Class-partitioned clustering (E2-BKI Sec. IV-B)
// =============================================================================

TEST_F(PrimitivesTest, ClassPartitionedKeepsMinorityClass) {
    // A 5 % minority class interleaved with a dominant one, no spatial gap.
    // A single spatial K-Means puts ~3 minority points in every ~62-point
    // cluster, where they cannot carry the primitive: Dempster's rule under
    // high conflict is dominated by the LAST masses fused, so whether the
    // class survives at all is decided by the order the points arrive in.
    // Class-partitioned clustering removes that exposure - every class is
    // clustered on its own and keeps exactly its own points.
    const int dominant_n = 1900;
    const int minority_n = 100;
    const int dominant_cls = 5;      // grass
    const int minority_cls = 4;      // dirt

    auto makePoints = [&](bool minority_first) {
        std::vector<SemanticPoint> dominant, minority;
        for (int i = 0; i < dominant_n; ++i) {
            SemanticPoint p;
            p.position = Eigen::Vector3d(10.0 * i / dominant_n,
                                         2.0 * std::fmod(i * 0.37, 1.0), 0.0);
            p.semantic_class = dominant_cls;
            p.semantic_confidence = 0.9f;
            p.uncertainty_semantic = 0.1;
            p.uncertainty_total = 0.1;
            dominant.push_back(p);
        }
        for (int i = 0; i < minority_n; ++i) {
            SemanticPoint p;
            p.position = Eigen::Vector3d(10.0 * i / minority_n,
                                         2.0 * std::fmod(i * 0.61, 1.0), 0.02);
            p.semantic_class = minority_cls;
            p.semantic_confidence = 0.9f;
            p.uncertainty_semantic = 0.1;
            p.uncertainty_total = 0.1;
            minority.push_back(p);
        }
        std::vector<SemanticPoint> out;
        out.reserve(dominant_n + minority_n);
        const auto& first  = minority_first ? minority : dominant;
        const auto& second = minority_first ? dominant : minority;
        out.insert(out.end(), first.begin(), first.end());
        out.insert(out.end(), second.begin(), second.end());
        return out;
    };

    // Points the primitive set attributes to a class.
    auto mass = [](const std::vector<GaussianPrimitive>& prims, int cls) {
        int n = 0;
        for (const auto& p : prims) if (p.semantic_class == cls) n += p.point_count;
        return n;
    };

    config_.target_primitives = 32;
    // Conflict filtering and splitting off: this test isolates the clustering.
    config_.conflict_threshold = 1.0;
    config_.split_on_conflict = false;
    config_.random_seed = 11;

    config_.class_partitioned = false;
    GaussianPrimitiveBuilder spatial_a(config_), spatial_b(config_);
    const auto sa = spatial_a.buildPrimitives(makePoints(true));
    const auto sb = spatial_b.buildPrimitives(makePoints(false));
    ASSERT_FALSE(sa.empty());
    ASSERT_FALSE(sb.empty());

    config_.class_partitioned = true;
    GaussianPrimitiveBuilder per_class_a(config_), per_class_b(config_);
    const auto pa = per_class_a.buildPrimitives(makePoints(true));
    const auto pb = per_class_b.buildPrimitives(makePoints(false));

    // Spatial-only: the minority class is absorbed and disappears entirely.
    EXPECT_EQ(mass(sa, minority_cls), 0)
        << "spatial-only clustering loses the 5 % minority class";
    // ... and the result is not even stable - the other point order lets the
    // minority hijack the mixed clusters instead.
    EXPECT_NE(mass(sa, minority_cls), mass(sb, minority_cls))
        << "spatial-only clustering is point-order dependent";

    // Class-partitioned: exactly the minority's own points, either order.
    EXPECT_EQ(mass(pa, minority_cls), minority_n);
    EXPECT_EQ(mass(pb, minority_cls), minority_n);
    EXPECT_EQ(mass(pa, dominant_cls), dominant_n);
}

TEST_F(PrimitivesTest, ClassPartitionedBudgetCoversEveryClass) {
    std::vector<SemanticPoint> points;
    for (int c : {0, 1, 2, 5}) {
        auto cluster = createCluster(Eigen::Vector3d(c * 3.0, 0, 0), 0.4, 40, c);
        points.insert(points.end(), cluster.begin(), cluster.end());
    }
    config_.class_partitioned = true;
    config_.target_primitives = 16;
    config_.conflict_threshold = 0.6;
    config_.random_seed = 5;
    builder_ = std::make_unique<GaussianPrimitiveBuilder>(config_);

    const auto primitives = builder_->buildPrimitives(points);
    std::set<int> classes;
    for (const auto& p : primitives) classes.insert(p.semantic_class);
    EXPECT_EQ(classes, (std::set<int>{0, 1, 2, 5}));
}

TEST_F(PrimitivesTest, VolumeBudgetFavoursSpreadOutClass) {
    // A dense, compact class and a sparse class spread over the same volume.
    // A point-count share gives the sparse class almost no clusters, so each
    // one spans the whole spread; a volume share gives the two classes
    // comparable cluster counts and therefore comparable primitive sizes.
    std::vector<SemanticPoint> points;
    auto add = [&points](const Eigen::Vector3d& pos, int cls) {
        SemanticPoint p;
        p.position = pos;
        p.semantic_class = cls;
        p.semantic_confidence = 0.9f;
        p.uncertainty_semantic = 0.1;
        p.uncertainty_total = 0.1;
        points.push_back(p);
    };
    // 1800 dense points in a 2 m box.
    for (int i = 0; i < 1800; ++i) {
        add(Eigen::Vector3d(2.0 * std::fmod(i * 0.013, 1.0),
                            2.0 * std::fmod(i * 0.029, 1.0), 0.0), 5);
    }
    // 200 sparse points over a 20 m line - same class everywhere.
    for (int i = 0; i < 200; ++i) {
        add(Eigen::Vector3d(20.0 * i / 200.0, 0.5, 0.5), 1);
    }

    auto maxSigmaOf = [](const std::vector<GaussianPrimitive>& prims, int cls) {
        double m = 0.0;
        for (const auto& p : prims)
            if (p.semantic_class == cls) m = std::max(m, std::sqrt(p.getEigenvalues()(2)));
        return m;
    };

    config_.class_partitioned = true;
    config_.target_primitives = 64;
    config_.conflict_threshold = 1.0;
    config_.random_seed = 31;

    config_.budget_voxel = 0.0;                  // point-count share
    GaussianPrimitiveBuilder by_count(config_);
    const auto pc = by_count.buildPrimitives(points);

    config_.budget_voxel = 0.2;                  // volume share
    GaussianPrimitiveBuilder by_volume(config_);
    const auto pv = by_volume.buildPrimitives(points);

    ASSERT_FALSE(pc.empty());
    ASSERT_FALSE(pv.empty());
    EXPECT_GT(maxSigmaOf(pc, 1), maxSigmaOf(pv, 1))
        << "a volume share must shrink the sparse class's primitives";
    // Raising a class's cluster count costs a few points: K-Means leaves some
    // clusters below min_points_per_primitive and those are skipped. Keep it
    // marginal - see the note in clusterSubset() for why folding them into a
    // neighbour is worse than losing them.
    EXPECT_GT(totalPoints(pv), 0.99 * points.size());
    EXPECT_GT(totalPoints(pc), 0.99 * points.size());
}

// =============================================================================
// Metric extent cap
// =============================================================================

TEST_F(PrimitivesTest, MaxExtentBoundsPrimitiveSize) {
    // One 6 m long, single-class band. Uncapped it becomes a handful of very
    // large primitives whose kernel support (l_j * sigma) covers everything
    // around them; capped, every primitive is small and no point is lost.
    std::vector<SemanticPoint> points;
    for (int i = 0; i < 600; ++i) {
        SemanticPoint p;
        p.position = Eigen::Vector3d(6.0 * i / 600.0, 0.1 * std::fmod(i * 0.41, 1.0), 0.0);
        p.semantic_class = 5;
        p.semantic_confidence = 0.9f;
        p.uncertainty_semantic = 0.1;
        p.uncertainty_total = 0.1;
        points.push_back(p);
    }

    auto maxSigma = [](const std::vector<GaussianPrimitive>& prims) {
        double m = 0.0;
        for (const auto& p : prims) m = std::max(m, std::sqrt(p.getEigenvalues()(2)));
        return m;
    };

    config_.target_primitives = 4;
    config_.conflict_threshold = 1.0;
    config_.random_seed = 21;
    config_.max_extent = 0.0;
    GaussianPrimitiveBuilder uncapped(config_);
    const auto big = uncapped.buildPrimitives(points);

    config_.max_extent = 0.2;
    GaussianPrimitiveBuilder capped(config_);
    const auto small = capped.buildPrimitives(points);

    ASSERT_FALSE(big.empty());
    ASSERT_FALSE(small.empty());
    EXPECT_GT(maxSigma(big), 0.2);
    // The covariance carries the regulariser eps*I, so allow a small margin.
    EXPECT_LE(maxSigma(small), 0.2 + 0.05);
    EXPECT_GT(small.size(), big.size());
    EXPECT_EQ(totalPoints(small), static_cast<int>(points.size()));
}

// =============================================================================
// Determinism
// =============================================================================

TEST_F(PrimitivesTest, SameSeedGivesIdenticalPrimitives) {
    std::vector<SemanticPoint> points;
    for (int c : {1, 4, 5, 6}) {
        auto cluster = createCluster(Eigen::Vector3d(c * 1.5, c * 0.5, 0), 1.2, 120, c);
        points.insert(points.end(), cluster.begin(), cluster.end());
    }

    config_.target_primitives = 24;
    config_.random_seed = 1234;
    config_.class_partitioned = true;
    config_.split_on_conflict = true;

    GaussianPrimitiveBuilder a(config_);
    GaussianPrimitiveBuilder b(config_);
    const auto pa = a.buildPrimitives(points);
    const auto pb = b.buildPrimitives(points);

    ASSERT_FALSE(pa.empty());
    ASSERT_EQ(pa.size(), pb.size());
    for (size_t i = 0; i < pa.size(); ++i) {
        EXPECT_EQ(pa[i].id, pb[i].id);
        EXPECT_EQ(pa[i].point_count, pb[i].point_count);
        EXPECT_EQ(pa[i].semantic_class, pb[i].semantic_class);
        EXPECT_NEAR((pa[i].centroid - pb[i].centroid).norm(), 0.0, 1e-12);
        EXPECT_NEAR((pa[i].covariance - pb[i].covariance).norm(), 0.0, 1e-12);
        EXPECT_NEAR(pa[i].conflict, pb[i].conflict, 1e-12);
    }

    // setSeed() must be equivalent to configuring the seed up front.
    PrimitiveConfig unseeded = config_;
    unseeded.random_seed = -1;
    GaussianPrimitiveBuilder c(unseeded);
    c.setSeed(1234);
    const auto pc = c.buildPrimitives(points);
    ASSERT_EQ(pa.size(), pc.size());
    for (size_t i = 0; i < pa.size(); ++i) {
        EXPECT_NEAR((pa[i].centroid - pc[i].centroid).norm(), 0.0, 1e-12);
    }
}

TEST_F(PrimitivesTest, MergePrimitives) {
    // Create two similar primitives
    GaussianPrimitive p1, p2;
    p1.centroid = Eigen::Vector3d(0, 0, 0);
    p1.covariance = Eigen::Matrix3d::Identity() * 0.1;
    p1.semantic_class = 1;
    p1.point_count = 30;
    p1.total_weight = 30.0;
    p1.uncertainty = 0.2;
    p1.class_probabilities = {0.1, 0.8, 0.1};
    
    p2.centroid = Eigen::Vector3d(0.1, 0, 0);
    p2.covariance = Eigen::Matrix3d::Identity() * 0.1;
    p2.semantic_class = 1;
    p2.point_count = 20;
    p2.total_weight = 20.0;
    p2.uncertainty = 0.2;
    p2.class_probabilities = {0.1, 0.8, 0.1};

    auto merged = builder_->mergePrimitives(p1, p2);
    
    // Should be merged into one
    EXPECT_EQ(merged.point_count, 50);
    EXPECT_EQ(merged.semantic_class, 1);
}


namespace {

/// K-Means++ and K-Means as defined, every distance computed in every round.
std::vector<int> plainKMeans(const std::vector<SemanticPoint>& points, int k, const PrimitiveConfig& cfg,
                             std::vector<Vector3d>& centroids) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(static_cast<uint64_t>(cfg.random_seed)));
    const int n = static_cast<int>(points.size());
    std::vector<double> weights(n), factor(n);
    for (int i = 0; i < n; ++i) {
        weights[i] = 1.0 / (points[i].uncertainty_total + 0.1);
        factor[i] = 1.0 + cfg.uncertainty_weight_lambda * points[i].uncertainty_total;
    }
    centroids.clear();
    std::discrete_distribution<size_t> first(weights.begin(), weights.end());
    centroids.push_back(points[first(rng)].position);
    while (static_cast<int>(centroids.size()) < k) {
        std::vector<double> nearest(n, std::numeric_limits<double>::max());
        for (int i = 0; i < n; ++i) {
            for (const auto& c : centroids) {
                nearest[i] = std::min(nearest[i], (points[i].position - c).squaredNorm() * factor[i]);
            }
        }
        std::discrete_distribution<size_t> next(nearest.begin(), nearest.end());
        centroids.push_back(points[next(rng)].position);
    }
    std::vector<int> assigned(n, 0);
    for (int iter = 0; iter < cfg.kmeans_max_iter; ++iter) {
        for (int i = 0; i < n; ++i) {
            double best = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const double d = (points[i].position - centroids[c]).squaredNorm() * factor[i];
                if (d < best) { best = d; assigned[i] = c; }
            }
        }
        std::vector<Vector3d> sum(k, Vector3d::Zero());
        std::vector<double> total(k, 0.0);
        for (int i = 0; i < n; ++i) {
            sum[assigned[i]] += weights[i] * points[i].position;
            total[assigned[i]] += weights[i];
        }
        double shift = 0.0;
        for (int c = 0; c < k; ++c) {
            if (total[c] > EPSILON) {
                sum[c] /= total[c];
                shift = std::max(shift, (sum[c] - centroids[c]).norm());
                centroids[c] = sum[c];
            } else {
                double worst = 0.0;
                int at = 0;
                for (int i = 0; i < n; ++i) {
                    const double d = (points[i].position - centroids[assigned[i]]).squaredNorm();
                    if (d > worst) { worst = d; at = i; }
                }
                centroids[c] = points[at].position;
                shift = std::numeric_limits<double>::max();
            }
        }
        if (shift < cfg.kmeans_tolerance) break;
    }
    return assigned;
}

}  // namespace

// The builder skips the distances that cannot change a group. The groups and
// the centroids must stay those of the full computation, bit by bit, also
// with ties (points on a grid, equal points) and with empty clusters.
TEST(KMeansShortcuts, KeepTheGroupsOfTheFullComputation) {
    for (int seed = 1; seed <= 4; ++seed) {
        for (int kind = 0; kind < 4; ++kind) {
            std::mt19937 rng(100 * seed + kind);
            std::uniform_real_distribution<double> u(0.0, 1.0);
            const int n = kind == 3 ? 60 : 1500;
            const int k = kind == 3 ? 40 : 60;
            std::vector<SemanticPoint> points(n);
            for (SemanticPoint& p : points) {
                if (kind == 0) {         // a volume
                    p.position = Vector3d(4.0 * u(rng), 3.0 * u(rng), 2.0 * u(rng));
                } else if (kind == 1) {  // a floor and a wall with depth noise
                    p.position = u(rng) < 0.6 ? Vector3d(5.0 * u(rng), 4.0 * u(rng), 0.02 * u(rng))
                                              : Vector3d(5.0 + 0.02 * u(rng), 4.0 * u(rng), 2.5 * u(rng));
                } else {                 // a grid: many equal distances and equal points
                    p.position = Vector3d(std::floor(12.0 * u(rng)), std::floor(9.0 * u(rng)), std::floor(3.0 * u(rng)));
                }
                p.uncertainty_total = kind == 2 ? 0.25 : u(rng);
            }
            PrimitiveConfig cfg;
            cfg.random_seed = seed;
            std::vector<Vector3d> full, fast;
            const std::vector<int> want = plainKMeans(points, k, cfg, full);
            const std::vector<int> got = GaussianPrimitiveBuilder(cfg).uncertaintyWeightedKMeans(points, k, fast);
            EXPECT_EQ(want, got) << "seed " << seed << " kind " << kind;
            ASSERT_EQ(full.size(), fast.size());
            for (std::size_t c = 0; c < full.size(); ++c) {
                EXPECT_EQ(full[c].x(), fast[c].x()) << "seed " << seed << " kind " << kind << " centroid " << c;
                EXPECT_EQ(full[c].y(), fast[c].y());
                EXPECT_EQ(full[c].z(), fast[c].z());
            }
        }
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "test_primitives");
    return RUN_ALL_TESTS();
}
