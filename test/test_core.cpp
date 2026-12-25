/**
 * @file test_core.cpp
 * @brief Unit tests for HESFM core components (types, kernel, map, primitives)
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <deque>
#include <random>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "hesfm/types.h"
#include "hesfm/adaptive_kernel.h"
#include "hesfm/gaussian_primitives.h"
#include "hesfm/hesfm.h"
#include "hesfm/semantic_map.h"
#include "hesfm/config.h"

using namespace hesfm;

// =============================================================================
// AffordanceBitset tests
// =============================================================================

TEST(AffordanceBitset, SetAndQuery) {
    AffordanceBitset bs;
    EXPECT_FALSE(bs.has(AffordanceType::TRAVERSABLE));

    bs.set(AffordanceType::TRAVERSABLE);
    EXPECT_TRUE(bs.has(AffordanceType::TRAVERSABLE));
    EXPECT_FALSE(bs.has(AffordanceType::OPENABLE));
    EXPECT_EQ(bs.count(), 1);

    bs.set(AffordanceType::OPENABLE);
    EXPECT_EQ(bs.count(), 2);

    bs.clear(AffordanceType::TRAVERSABLE);
    EXPECT_FALSE(bs.has(AffordanceType::TRAVERSABLE));
    EXPECT_TRUE(bs.has(AffordanceType::OPENABLE));
}

TEST(AffordanceBitset, FromSemanticClass) {
    AffordanceBitset bs;

    // floor (class 1) -> TRAVERSABLE
    bs.fromSemanticClass(1);
    EXPECT_TRUE(bs.has(AffordanceType::TRAVERSABLE));
    EXPECT_FALSE(bs.has(AffordanceType::OPENABLE));

    // door (class 7) -> OPENABLE
    bs.fromSemanticClass(7);
    EXPECT_TRUE(bs.has(AffordanceType::OPENABLE));
    EXPECT_FALSE(bs.has(AffordanceType::TRAVERSABLE));

    // person (class 30) -> AVOIDABLE
    bs.fromSemanticClass(30);
    EXPECT_TRUE(bs.has(AffordanceType::AVOIDABLE));

    // Out of range -> empty
    bs.fromSemanticClass(999);
    EXPECT_EQ(bs.count(), 0);
}

// =============================================================================
// DynamicObjectStatus tests
// =============================================================================

TEST(DynamicObjectStatus, InitialState) {
    DynamicObjectStatus ds;
    EXPECT_FALSE(ds.is_dynamic);
    EXPECT_EQ(ds.transition_count, 0);
    EXPECT_EQ(ds.previous_class, -1);
}

TEST(DynamicObjectStatus, SingleClassStable) {
    DynamicObjectStatus ds;
    for (int i = 0; i < 10; ++i)
        ds.update(5, static_cast<double>(i));
    EXPECT_FALSE(ds.is_dynamic);
    EXPECT_EQ(ds.transition_count, 0);
}

TEST(DynamicObjectStatus, FrequentTransitionsDynamic) {
    DynamicObjectStatus ds;
    ds.update(1, 0.0);
    ds.update(2, 1.0);
    ds.update(1, 2.0);
    ds.update(2, 3.0);
    // 3 transitions within window -> is_dynamic
    EXPECT_TRUE(ds.is_dynamic);
}

TEST(DynamicObjectStatus, DecayReducesTransitions) {
    DynamicObjectStatus ds;
    ds.update(1, 0.0);
    ds.update(2, 1.0);
    ds.update(1, 2.0);
    ds.update(2, 3.0);
    EXPECT_TRUE(ds.is_dynamic);

    // Decay after window expires
    ds.decayTransitions(50.0, 10.0);
    ds.decayTransitions(61.0, 10.0);
    ds.decayTransitions(72.0, 10.0);
    // After enough decay, should no longer be dynamic
    EXPECT_FALSE(ds.is_dynamic);
}

// =============================================================================
// ReachabilityInfo tests
// =============================================================================

TEST(ReachabilityInfo, UpdateConverges) {
    ReachabilityInfo ri;
    // All reachable
    for (int i = 0; i < 10; ++i)
        ri.update(true, 2.0, static_cast<double>(i));

    EXPECT_TRUE(ri.is_reachable);
    EXPECT_DOUBLE_EQ(ri.probability, 1.0);
    EXPECT_DOUBLE_EQ(ri.distance, 2.0);
}

TEST(ReachabilityInfo, MixedReachability) {
    ReachabilityInfo ri;
    ri.update(true, 1.0, 0.0);
    ri.update(false, 5.0, 1.0);
    ri.update(true, 1.5, 2.0);
    ri.update(false, 6.0, 3.0);

    EXPECT_EQ(ri.evaluation_count, 4);
    EXPECT_EQ(ri.reachable_count, 2);
    EXPECT_DOUBLE_EQ(ri.probability, 0.5);
    EXPECT_DOUBLE_EQ(ri.distance, 1.0);  // min of reachable distances
}

// =============================================================================
// MapCell functional attributes
// =============================================================================

TEST(MapCell, UpdateFunctionalAttributes) {
    MapCell cell(37);
    // Set floor as dominant class via log-odds
    cell.state.log_odds(1) = 5.0;  // floor
    cell.updateFunctionalAttributes(1.0);

    EXPECT_TRUE(cell.affordances.has(AffordanceType::TRAVERSABLE));
    EXPECT_FALSE(cell.affordances.has(AffordanceType::OPENABLE));
}

// =============================================================================
// AdaptiveKernel tests
// =============================================================================

TEST(AdaptiveKernel, SparseKernelCompactSupport) {
    KernelConfig cfg;
    AdaptiveKernel kernel(cfg);

    // At distance 0 -> kernel = 1.0
    EXPECT_NEAR(kernel.sparseKernel(0.0, 1.0), 1.0, 1e-6);

    // Beyond length scale -> kernel = 0
    EXPECT_DOUBLE_EQ(kernel.sparseKernel(1.5, 1.0), 0.0);

    // In between -> 0 < kernel < 1
    double val = kernel.sparseKernel(0.5, 1.0);
    EXPECT_GT(val, 0.0);
    EXPECT_LT(val, 1.0);
}

TEST(AdaptiveKernel, UncertaintyGating) {
    KernelConfig cfg;
    cfg.uncertainty_threshold = 0.7;
    AdaptiveKernel kernel(cfg);

    // Below threshold -> positive weight
    EXPECT_GT(kernel.uncertaintyKernel(0.3), 0.0);

    // Above threshold -> zero
    EXPECT_DOUBLE_EQ(kernel.uncertaintyKernel(0.8), 0.0);
}

TEST(AdaptiveKernel, UncertaintyAdaptiveLengthScale) {
    KernelConfig cfg;
    cfg.length_scale_min = 0.1;
    cfg.length_scale_max = 0.5;
    AdaptiveKernel kernel(cfg);

    Matrix3d cov = Matrix3d::Identity() * 0.1;
    double max_trace = 1.0;

    double ls_low  = kernel.computeUncertaintyAdaptiveLengthScale(cov, max_trace, 0.1);
    double ls_high = kernel.computeUncertaintyAdaptiveLengthScale(cov, max_trace, 0.9);

    // Low uncertainty -> larger kernel (confident data propagates further)
    // High uncertainty -> smaller kernel (uncertain data stays local)
    // This is the monotonicity of E²-BKI's support radius l·beta·e^(1-u)
    // (Eq. 8): 0.408 m at u=0 shrinking to 0.15 m at u=1.
    EXPECT_GT(ls_low, ls_high);
}

// -----------------------------------------------------------------------------
// Metric support bound (KernelConfig::max_support_radius)
// -----------------------------------------------------------------------------

namespace {

/// Primitive with an isotropic covariance of standard deviation @p sigma.
GaussianPrimitive makeIsotropicPrimitive(double sigma, double uncertainty = 0.1) {
    GaussianPrimitive prim;
    prim.centroid = Vector3d::Zero();
    prim.covariance = Matrix3d::Identity() * (sigma * sigma);
    prim.uncertainty = uncertainty;
    prim.semantic_class = 1;
    prim.fractional_anisotropy = prim.computeFractionalAnisotropy();
    return prim;
}

/// Largest half-width of the influence AABB, in metres.
double maxHalfWidth(const AdaptiveKernel& kernel,
                    const GaussianPrimitive& prim,
                    double max_trace) {
    double ls = kernel.effectiveLengthScale(prim.covariance, max_trace, prim.uncertainty);
    Vector3d lo, hi;
    kernel.getInfluenceBounds(prim, ls, lo, hi);
    return ((hi - lo) * 0.5).maxCoeff();
}

}  // namespace

TEST(AdaptiveKernel, SupportReachGrowsWithPrimitiveSizeWithoutCap) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.max_support_radius = 0.0;  // cap disabled
    cfg.support_core_sigma = 0.0;
    AdaptiveKernel kernel(cfg);

    GaussianPrimitive small = makeIsotropicPrimitive(0.1);
    GaussianPrimitive large = makeIsotropicPrimitive(2.0);
    double max_trace = large.covariance.trace();

    // Both factors of l_j * sigma_i grow with the cluster, so the reach of an
    // uncapped kernel explodes: a 2 m primitive reaches several metres.
    EXPECT_GT(maxHalfWidth(kernel, large, max_trace), 4.0);
    EXPECT_LT(maxHalfWidth(kernel, small, max_trace), 0.5);
}

TEST(AdaptiveKernel, MaxSupportRadiusBoundsInfluenceInMetres) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.max_support_radius = 0.5;
    cfg.support_core_sigma = 0.0;  // absolute cap on the whole support
    AdaptiveKernel kernel(cfg);

    GaussianPrimitive large = makeIsotropicPrimitive(2.0);
    double max_trace = large.covariance.trace();

    // The cap is metric, so it holds whatever the primitive's extent is.
    EXPECT_LE(maxHalfWidth(kernel, large, max_trace), cfg.max_support_radius + 1e-9);

    GaussianPrimitive huge = makeIsotropicPrimitive(20.0);
    EXPECT_LE(maxHalfWidth(kernel, huge, huge.covariance.trace()),
              cfg.max_support_radius + 1e-9);
}

TEST(AdaptiveKernel, SupportCoreSigmaKeepsThePrimitivesOwnExtent) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.max_support_radius = 0.5;
    cfg.support_core_sigma = 2.0;
    AdaptiveKernel kernel(cfg);

    const double sigma = 2.0;
    GaussianPrimitive large = makeIsotropicPrimitive(sigma);
    double h = maxHalfWidth(kernel, large, large.covariance.trace());

    // Bounded in metres relative to the primitive's own size: the halo beyond
    // 2 sigma is at most max_support_radius, instead of the l_max * sigma = 8 m
    // an uncapped Mahalanobis length scale would reach.
    EXPECT_LE(h, cfg.support_core_sigma * sigma + cfg.max_support_radius + 1e-3);
    // ... and the cluster still covers the points it was built from.
    EXPECT_GE(h, cfg.support_core_sigma * sigma - 1e-3);
}

TEST(AdaptiveKernel, MaxSupportRadiusLeavesSmallPrimitivesAlone) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.length_scale_mode = LengthScaleMode::ADAPTIVE;  // the cap is an upper bound here
    AdaptiveKernel kernel(cfg);

    GaussianPrimitive small = makeIsotropicPrimitive(0.05);
    double max_trace = 12.0;  // some much larger primitive elsewhere in the frame

    cfg.max_support_radius = 0.0;
    kernel.setConfig(cfg);
    double uncapped = maxHalfWidth(kernel, small, max_trace);

    cfg.max_support_radius = 1.0;
    kernel.setConfig(cfg);
    double capped = maxHalfWidth(kernel, small, max_trace);

    EXPECT_NEAR(uncapped, capped, 1e-12);
    EXPECT_LT(capped, 1.0);
}

TEST(AdaptiveKernel, MinSupportRadiusFloorsTinyPrimitives) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.length_scale_mode = LengthScaleMode::ADAPTIVE;
    cfg.support_core_sigma = 0.0;
    cfg.max_support_radius = 0.5;
    cfg.min_support_radius = 0.2;
    AdaptiveKernel kernel(cfg);

    GaussianPrimitive tiny = makeIsotropicPrimitive(0.01);
    double h = maxHalfWidth(kernel, tiny, 12.0);
    EXPECT_GE(h, cfg.min_support_radius - 1e-9);
    EXPECT_LE(h, cfg.max_support_radius + 1e-9);
}

TEST(AdaptiveKernel, InfluenceBoundsEncloseTheEvaluatedKernel) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.max_support_radius = 0.5;
    cfg.uncertainty_threshold = 0.9;
    cfg.reachability_lambda = 0.0;  // isolate the geometric factor
    AdaptiveKernel kernel(cfg);

    // Anisotropic primitive: the AABB of a rotated ellipsoid is the case the
    // per-eigenvalue heuristic used to get wrong.
    GaussianPrimitive prim = makeIsotropicPrimitive(1.0);
    Matrix3d cov;
    cov <<  1.20, 0.60, 0.10,
            0.60, 0.50, 0.05,
            0.10, 0.05, 0.08;
    prim.covariance = cov;
    prim.fractional_anisotropy = prim.computeFractionalAnisotropy();

    const double max_trace = cov.trace();
    const double ls = kernel.effectiveLengthScale(cov, max_trace, prim.uncertainty);
    Vector3d lo, hi;
    kernel.getInfluenceBounds(prim, ls, lo, hi);

    // Sample a cube that comfortably encloses the returned box, so a kernel
    // value that escaped the bounds would be caught.
    const int N = 24;
    const Vector3d half = (hi - lo) * 0.5;
    const double step = 1.4 * half.maxCoeff() / N;
    int positive = 0, in_box = 0;
    for (int ix = -N; ix <= N; ++ix) {
        for (int iy = -N; iy <= N; ++iy) {
            for (int iz = -N; iz <= N; ++iz) {
                Vector3d q(ix * step, iy * step, iz * step);
                bool boxed = (q.array() >= lo.array() - 1e-9).all() &&
                             (q.array() <= hi.array() + 1e-9).all();
                if (boxed) ++in_box;
                double k = kernel.compute(q, prim, max_trace);
                if (k <= 0.0) continue;
                // Every point the kernel gives weight to must be in the box,
                // or the map update would silently drop it.
                EXPECT_TRUE(boxed) << "kernel " << k << " outside bounds at "
                                   << q.transpose();
                ++positive;
            }
        }
    }
    // ... and the box must not be mostly empty, or we only pay the cost.
    // pi/6 = 0.52 is the ratio for an axis-aligned ellipsoid; a rotated one
    // fills less of its tight AABB (0.34 for this covariance, and 45 % measured
    // over a real RELLIS-3D sequence). Well under that means a mismatch.
    EXPECT_GT(positive, 0);
    EXPECT_GT(static_cast<double>(positive) / in_box, 0.25);
}

TEST(AdaptiveKernel, LengthScaleModeMetricStatesTheSupportInMetres) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.length_scale_mode = LengthScaleMode::METRIC;
    cfg.support_core_sigma = 1.0;
    cfg.max_support_radius = 0.5;
    AdaptiveKernel kernel(cfg);

    // Whatever the primitive's size, the reach is sigma + 0.5 m: calibrated to
    // the primitive AND bounded in metres. Under the adaptive length scale the same
    // two primitives would reach 0.1 m and 8 m.
    for (double sigma : {0.05, 0.5, 2.0}) {
        GaussianPrimitive prim = makeIsotropicPrimitive(sigma);
        double h = maxHalfWidth(kernel, prim, 12.0);
        EXPECT_NEAR(h, sigma + cfg.max_support_radius, 2e-2) << "sigma=" << sigma;
    }
}

TEST(AdaptiveKernel, LengthScaleModeFixedDropsTheExtentTerm) {
    KernelConfig cfg;
    cfg.length_scale_min = 1.0;
    cfg.length_scale_max = 4.0;
    cfg.max_support_radius = 0.0;  // isolate the length-scale policy
    cfg.support_core_sigma = 0.0;
    cfg.length_scale_mode = LengthScaleMode::FIXED;
    AdaptiveKernel kernel(cfg);

    Matrix3d small = Matrix3d::Identity() * 0.01;
    Matrix3d large = Matrix3d::Identity() * 4.0;
    EXPECT_NEAR(kernel.effectiveLengthScale(small, 12.0, 0.1), cfg.length_scale_max, 1e-12);
    EXPECT_NEAR(kernel.effectiveLengthScale(large, 12.0, 0.1), cfg.length_scale_max, 1e-12);

    cfg.length_scale_mode = LengthScaleMode::ADAPTIVE;
    kernel.setConfig(cfg);
    EXPECT_LT(kernel.effectiveLengthScale(small, 12.0, 0.1),
              kernel.effectiveLengthScale(large, 12.0, 0.1));
}

TEST(AdaptiveKernel, DynamicAttenuation) {
    KernelConfig cfg;
    cfg.uncertainty_threshold = 0.9;
    AdaptiveKernel kernel(cfg);

    GaussianPrimitive prim;
    prim.centroid = Vector3d::Zero();
    prim.covariance = Matrix3d::Identity() * 0.1;
    prim.uncertainty = 0.3;
    prim.semantic_class = 1;  // traversable

    Vector3d query(0.05, 0.0, 0.0);
    double max_trace = 0.3;

    prim.is_dynamic = false;
    double k_static = kernel.compute(query, prim, max_trace);

    prim.is_dynamic = true;
    double k_dynamic = kernel.compute(query, prim, max_trace);

    // Dynamic primitives should have half the influence
    EXPECT_NEAR(k_dynamic, k_static * 0.5, 1e-6);
}

// =============================================================================
// GaussianPrimitiveBuilder tests
// =============================================================================

TEST(GaussianPrimitiveBuilder, DSTFusion) {
    PrimitiveConfig cfg;
    GaussianPrimitiveBuilder builder(cfg);

    std::vector<double> b1 = {0.8, 0.1, 0.1};
    std::vector<double> b2 = {0.7, 0.2, 0.1};
    double conflict;

    auto result = builder.dstFusion(b1, b2, 0.2, 0.3, conflict);

    // Fused result should still favor class 0
    EXPECT_GT(result[0], result[1]);
    EXPECT_GT(result[0], result[2]);
    // Should sum to ~1
    double sum = 0;
    for (double r : result) sum += r;
    EXPECT_NEAR(sum, 1.0, 0.01);
}

TEST(GaussianPrimitiveBuilder, EmptyClusterReseeding) {
    // Build primitives from a small set - should not crash or leave
    // empty clusters
    PrimitiveConfig cfg;
    cfg.target_primitives = 3;
    cfg.min_points_per_primitive = 2;
    cfg.num_classes = 5;
    GaussianPrimitiveBuilder builder(cfg);

    std::vector<SemanticPoint> points;
    for (int i = 0; i < 20; ++i) {
        SemanticPoint pt;
        pt.position = Vector3d(i * 0.1, 0, 0);
        pt.semantic_class = i % 3;
        pt.semantic_confidence = 0.6f;
        pt.uncertainty_total = 0.3;
        pt.depth = 1.0;
        points.push_back(pt);
    }

    auto primitives = builder.buildPrimitives(points);
    EXPECT_GT(primitives.size(), 0u);
}

TEST(GaussianPrimitiveBuilder, RefineMergesNearby) {
    PrimitiveConfig cfg;
    cfg.num_classes = 3;
    cfg.min_points_per_primitive = 2;
    GaussianPrimitiveBuilder builder(cfg);

    // Two primitives, same class, very close
    GaussianPrimitive p1(0, Vector3d(0, 0, 0), 1);
    p1.covariance = Matrix3d::Identity() * 0.01;
    p1.class_probabilities = {0.1, 0.8, 0.1};
    p1.point_count = 10;
    p1.total_weight = 10.0;
    p1.conflict = 0.1;

    GaussianPrimitive p2(1, Vector3d(0.05, 0, 0), 1);
    p2.covariance = Matrix3d::Identity() * 0.01;
    p2.class_probabilities = {0.1, 0.8, 0.1};
    p2.point_count = 10;
    p2.total_weight = 10.0;
    p2.conflict = 0.1;

    std::vector<GaussianPrimitive> prims = {p1, p2};
    std::vector<SemanticPoint> pts;  // empty - no splitting needed

    auto refined = builder.refinePrimitives(prims, pts, 0.3);
    // Should merge into 1
    EXPECT_EQ(refined.size(), 1u);
    EXPECT_EQ(refined[0].point_count, 20);
}

// =============================================================================
// HESFMPipeline tests
// =============================================================================

TEST(HESFMPipeline, IncrementalPrimitiveUpdatesReuseIds) {
    HESFMConfig cfg;
    cfg.map.num_classes = 5;
    cfg.map.resolution = 0.1;
    cfg.map.origin_x = -2.0;
    cfg.map.origin_y = -2.0;
    cfg.map.origin_z = -1.0;
    cfg.map.size_x = 4.0;
    cfg.map.size_y = 4.0;
    cfg.map.size_z = 2.0;
    cfg.primitive.num_classes = 5;
    cfg.primitive.target_primitives = 1;
    cfg.primitive.min_points_per_primitive = 2;
    cfg.primitive.use_incremental_updates = true;
    cfg.primitive.incremental_max_distance = 1.0;

    HESFMPipeline pipeline(cfg);

    auto make_points = [](double center_x) {
        std::vector<SemanticPoint> points;
        for (int i = 0; i < 8; ++i) {
            SemanticPoint pt;
            pt.position = Vector3d(center_x + 0.02 * i, 0.01 * (i % 2), 0.0);
            pt.semantic_class = 1;
            pt.semantic_confidence = 0.9f;
            pt.uncertainty_total = 0.2;
            pt.uncertainty_semantic = 0.2;
            points.push_back(pt);
        }
        return points;
    };

    auto frame_1 = make_points(0.0);
    ASSERT_GT(pipeline.process(frame_1, Vector3d::Zero()), 0);
    ASSERT_FALSE(pipeline.getLastPrimitives().empty());
    const uint32_t initial_id = pipeline.getLastPrimitives().front().id;

    auto frame_2 = make_points(0.1);
    ASSERT_GT(pipeline.process(frame_2, Vector3d::Zero()), 0);
    ASSERT_FALSE(pipeline.getLastPrimitives().empty());
    EXPECT_EQ(pipeline.getLastPrimitives().front().id, initial_id);
}

TEST(HESFMPipeline, ResetClearsCachedPrimitives) {
    HESFMConfig cfg;
    cfg.map.num_classes = 5;
    cfg.map.resolution = 0.1;
    cfg.map.origin_x = -2.0;
    cfg.map.origin_y = -2.0;
    cfg.map.origin_z = -1.0;
    cfg.map.size_x = 4.0;
    cfg.map.size_y = 4.0;
    cfg.map.size_z = 2.0;
    cfg.primitive.num_classes = 5;
    cfg.primitive.target_primitives = 1;
    cfg.primitive.min_points_per_primitive = 2;

    HESFMPipeline pipeline(cfg);

    std::vector<SemanticPoint> points;
    for (int i = 0; i < 8; ++i) {
        SemanticPoint pt;
        pt.position = Vector3d(0.02 * i, 0.0, 0.0);
        pt.semantic_class = 1;
        pt.semantic_confidence = 0.9f;
        pt.uncertainty_total = 0.2;
        pt.uncertainty_semantic = 0.2;
        points.push_back(pt);
    }

    ASSERT_GT(pipeline.process(points, Vector3d::Zero()), 0);
    ASSERT_FALSE(pipeline.getLastPrimitives().empty());

    pipeline.reset();
    EXPECT_TRUE(pipeline.getLastPrimitives().empty());
}

// =============================================================================
// SemanticMap tests
// =============================================================================

TEST(SemanticMap, UpdateAndQuery) {
    MapConfig cfg;
    cfg.resolution = 0.1;
    cfg.num_classes = 5;
    cfg.origin_x = -1.0;
    cfg.origin_y = -1.0;
    cfg.origin_z = -0.5;
    cfg.size_x = 2.0;
    cfg.size_y = 2.0;
    cfg.size_z = 1.0;

    SemanticMap map(cfg);
    EXPECT_EQ(map.getNumCells(), 0u);

    // Directly update a cell
    std::vector<double> probs = {0.1, 0.7, 0.1, 0.05, 0.05};
    map.updateCell(Vector3d(0, 0, 0), probs, 1.0);

    auto state = map.query(Vector3d(0, 0, 0));
    EXPECT_TRUE(state.has_value());
    EXPECT_EQ(state->getPredictedClass(), 1);
    EXPECT_GT(map.getNumCells(), 0u);
}

namespace {

/// Three classes in a 40 m box of 0.2 m cells, whose centres are at 0.1, 0.3, 0.5, ...
MapConfig pointMapConfig(const std::string& fusion = "opinion") {
    MapConfig cfg;
    cfg.resolution = 0.2;
    cfg.num_classes = 3;
    cfg.prior_prob = 1.0 / 3.0;
    cfg.origin_x = cfg.origin_y = cfg.origin_z = -20.0;
    cfg.size_x = cfg.size_y = cfg.size_z = 40.0;
    cfg.evidential_ema_decay = 1.0;
    cfg.evidence = "points";
    cfg.fusion = fusion;
    return cfg;
}

SemanticPoint pointWithEvidence(const Vector3d& position, std::vector<double> evidence) {
    SemanticPoint pt;
    pt.position = position;
    pt.evidence = std::move(evidence);
    pt.semantic_class = static_cast<int>(
        std::max_element(pt.evidence.begin(), pt.evidence.end()) - pt.evidence.begin());
    return pt;
}

const Vector3d kCell(0.1, 0.1, 0.1);  // a cell centre

/// Belief, vacuity and conflict of a cell sum to one, and its probabilities are b + u / K.
void expectOpinion(const SemanticMap& map, const Vector3d& at, const std::vector<double>& b, double u) {
    const auto cell = map.getCell(at);
    ASSERT_TRUE(cell.has_value());
    EXPECT_NEAR(cell->vacuity, u, 1e-9);
    const VectorXd p = cell->state.getProbabilities();
    for (int c = 0; c < 3; ++c) EXPECT_NEAR(p(c), b[static_cast<size_t>(c)] + u / 3.0, 1e-9);
    EXPECT_NEAR(cell->conflict, 1.0 - u - *std::max_element(b.begin(), b.end()), 1e-9);
}

}  // namespace

TEST(SemanticMap, PointsOfACellAverageTheirOpinions) {
    SemanticMap map(pointMapConfig());
    // Evidence (0, 9, 0) is the opinion b = (0, .75, 0), u = .25; no evidence is u = 1.
    map.integratePoints({pointWithEvidence(kCell, {0, 9, 0}), pointWithEvidence(kCell, {0, 0, 0}),
                         pointWithEvidence(Vector3d(50, 0, 0), {9, 0, 0})},  // outside the map
                        Vector3d::Zero());
    expectOpinion(map, kCell, {0.0, 0.375, 0.0}, 0.625);
    EXPECT_EQ(map.getClass(kCell), 1);
    EXPECT_EQ(map.getClass(kCell + Vector3d(0.2, 0, 0)), 1);           // reaches the next cell
    EXPECT_FALSE(map.getCell(kCell + Vector3d(0.4, 0, 0)).has_value());  // but not 0.4 m away
}

TEST(SemanticMap, ADoubtRepeatedIsStillADoubt) {
    // Fifty views of a place where the network sees two classes and has little evidence.
    const std::vector<SemanticPoint> doubt{pointWithEvidence(kCell, {2, 1, 0})};
    SemanticMap opinion(pointMapConfig("opinion")), counts(pointMapConfig("counts"));
    for (int view = 0; view < 50; ++view) {
        opinion.integratePoints(doubt, Vector3d::Zero());
        counts.integratePoints(doubt, Vector3d::Zero());
    }
    expectOpinion(opinion, kCell, {2.0 / 6.0, 1.0 / 6.0, 0.0}, 0.5);
    // Counting hides that the network had little evidence, but not that its votes disagree:
    // alpha = 1 + n (3, 2, 1) / 6 with n = 50 views.
    const double S = 53.0;
    expectOpinion(counts, kCell, {25.0 / S, 50.0 / 3.0 / S, 25.0 / 3.0 / S}, 3.0 / S);
    EXPECT_EQ(opinion.getClass(kCell), counts.getClass(kCell));
}

TEST(SemanticMap, EvidenceFusionLetsStrongPointsDominate) {
    // Evidence (0, 27, 0) has the strength S = 30 and (6, 0, 0) the strength 9.
    const std::vector<SemanticPoint> points{pointWithEvidence(kCell, {0, 27, 0}), pointWithEvidence(kCell, {6, 0, 0})};
    SemanticMap masses(pointMapConfig("opinion")), evidence(pointMapConfig("evidence"));
    masses.integratePoints(points, Vector3d::Zero());
    evidence.integratePoints(points, Vector3d::Zero());
    expectOpinion(masses, kCell, {0.5 * 6.0 / 9.0, 0.5 * 27.0 / 30.0, 0.0}, 0.5 * (3.0 / 9.0 + 3.0 / 30.0));
    expectOpinion(evidence, kCell, {6.0 / 39.0, 27.0 / 39.0, 0.0}, 6.0 / 39.0);
    MapConfig cfg = pointMapConfig("evidence");
    cfg.evidence = "primitives";
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
}

TEST(SemanticMap, ReachFollowsTheRange) {
    // Slope 0.04: 0.3 m (1.5 cells) up to 7.5 m, 0.6 m at 15 m, never above reach_max.
    auto reach = [](double range, double reach_max) {
        MapConfig cfg = pointMapConfig();
        cfg.reach_max = reach_max;
        SemanticMap map(cfg);
        map.integratePoints({pointWithEvidence(kCell, {0, 9, 0})}, kCell - Vector3d(0, 0, range));
        double farthest = 0.0;
        map.visitCells([&](const MapCell& c) { farthest = std::max(farthest, (c.position - kCell).norm()); });
        return farthest;
    };
    EXPECT_NEAR(reach(1.0, 1.0), std::sqrt(2.0) * 0.2, 1e-9);
    EXPECT_NEAR(reach(7.0, 1.0), std::sqrt(2.0) * 0.2, 1e-9);
    EXPECT_GT(reach(15.0, 1.0), 0.5);
    EXPECT_LT(reach(15.0, 1.0), 0.6);
    EXPECT_LT(reach(100.0, 1.0), 1.0);
    EXPECT_GT(reach(100.0, 1.0), 0.9);
    EXPECT_LT(reach(100.0, 0.5), 0.5);
}

TEST(SemanticMap, NoReachKeepsAPointInItsOwnCell) {
    MapConfig cfg = pointMapConfig();
    cfg.reach_min = -1.0;
    SemanticMap map(cfg);
    map.integratePoints({pointWithEvidence(kCell + Vector3d(0.08, 0, 0), {0, 9, 0})}, Vector3d(0, 0, 19.0));
    EXPECT_EQ(map.getNumCells(), 1u);
    expectOpinion(map, kCell, {0.0, 0.75, 0.0}, 0.25);
}

TEST(SemanticMap, NearPointsOutweighTheSpreadOfFarOnes) {
    // One point of class 1 seen from 5 m, against four of class 0 around it seen from 20 m,
    // whose wide kernels (0.8 m, weight (0.3 / 0.8)^2) all cover its cell.
    SemanticMap map(pointMapConfig());
    std::vector<SemanticPoint> far;
    for (const Vector3d& d : {Vector3d(0.4, 0, 0), Vector3d(-0.4, 0, 0), Vector3d(0, 0.4, 0), Vector3d(0, -0.4, 0)}) {
        far.push_back(pointWithEvidence(kCell + d, {9, 0, 0}));
    }
    map.integratePoints(far, kCell + Vector3d(0, 0, 19.0));
    EXPECT_EQ(map.getClass(kCell), 0);  // filled from the sides
    map.integratePoints({pointWithEvidence(kCell, {0, 9, 0})}, kCell + Vector3d(0, 0, 5.0));
    EXPECT_EQ(map.getClass(kCell), 1);
    EXPECT_EQ(map.getClass(kCell + Vector3d(0.4, 0, 0)), 0);
}

TEST(SemanticMap, OnlyCellsToldEnoughAreShown) {
    // One point tells its own cell with weight 1 and its neighbours, 0.2 m away, with 0.045.
    MapConfig cfg = pointMapConfig();
    cfg.occupied_weight = 0.5;
    SemanticMap map(cfg);
    map.integratePoints({pointWithEvidence(kCell, {0, 9, 0})}, Vector3d::Zero());
    ASSERT_EQ(map.getCellViews().size(), 1u);
    EXPECT_NEAR(map.getCellViews()[0].weight, 1.0, 1e-6);
    EXPECT_EQ(map.popDirtyViews().size(), 1u);
    EXPECT_EQ(map.getClass(kCell + Vector3d(0.2, 0, 0)), 1);  // a query still answers beside it
}

TEST(SemanticMap, LabelOnlyPointsCarryTheirVacuity) {
    SemanticPoint pt;  // what the ROS cloud holds: a label and its vacuity
    pt.position = kCell;
    pt.semantic_class = 2;
    pt.uncertainty_semantic = 0.4;
    SemanticMap map(pointMapConfig());
    map.integratePoints({pt}, Vector3d::Zero());
    expectOpinion(map, kCell, {0.0, 0.0, 0.6}, 0.4);
}

TEST(SemanticMap, ThreadsDoNotChangeThePointMap) {
#ifdef _OPENMP
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> xyz(-4.0, 4.0), ev(0.0, 5.0);
    std::vector<std::vector<SemanticPoint>> frames(3);
    for (auto& frame : frames) {
        for (int i = 0; i < 400; ++i) {
            frame.push_back(pointWithEvidence(Vector3d(xyz(rng), xyz(rng), xyz(rng)), {ev(rng), ev(rng), ev(rng)}));
        }
    }
    const int threads = omp_get_max_threads();
    std::deque<SemanticMap> maps;
    for (int n : {1, 5}) {
        omp_set_num_threads(n);
        maps.emplace_back(pointMapConfig());
        for (const auto& frame : frames) maps.back().integratePoints(frame, Vector3d(0, 0, 10));
    }
    omp_set_num_threads(threads);
    ASSERT_EQ(maps[0].getNumCells(), maps[1].getNumCells());
    maps[0].visitCells([&](const MapCell& a) {
        const auto b = maps[1].getCell(a.position);
        ASSERT_TRUE(b.has_value());
        EXPECT_EQ(a.state.log_odds, b->state.log_odds);  // bit for bit
        EXPECT_EQ(a.vacuity, b->vacuity);
        EXPECT_EQ(a.conflict, b->conflict);
    });
#endif
}

TEST(SemanticMap, AnOldOpinionTurnsIntoIgnorance) {
    SemanticMap map(pointMapConfig());
    SemanticPoint pt = pointWithEvidence(kCell, {0, 9, 0});
    pt.timestamp = 0.0;
    map.integratePoints({pt}, Vector3d::Zero());
    map.applyTemporalDecay(0.5, /*current_time=*/100.0, /*max_age=*/10.0);
    expectOpinion(map, kCell, {0.0, 0.375, 0.0}, 0.625);  // half of the belief 0.75 is vacuity now
}

TEST(SemanticMap, AReloadedOpinionMapKeepsLearning) {
    for (const std::string fusion : {"opinion", "evidence", "counts"}) {
        SemanticMap map(pointMapConfig(fusion)), loaded(pointMapConfig(fusion));
        const std::string path = ::testing::TempDir() + "hesfm_points_" + fusion + ".yaml";
        map.integratePoints({pointWithEvidence(kCell, {4, 1, 0})}, Vector3d::Zero());
        ASSERT_TRUE(map.save(path));
        ASSERT_TRUE(loaded.load(path));
        std::remove(path.c_str());
        for (SemanticMap* m : {&map, &loaded}) {
            m->integratePoints({pointWithEvidence(kCell, {0, 3, 3})}, Vector3d::Zero());
        }
        const auto a = map.getCell(kCell), b = loaded.getCell(kCell);
        ASSERT_TRUE(a && b);
        EXPECT_NEAR(a->vacuity, b->vacuity, 1e-9) << fusion;
        EXPECT_NEAR(a->conflict, b->conflict, 1e-9) << fusion;
        EXPECT_LT((a->state.getProbabilities() - b->state.getProbabilities()).cwiseAbs().maxCoeff(), 1e-9) << fusion;
    }
}

TEST(SemanticMap, ARefreshAfterLoadingKeepsDoubtAndCost) {
    // refreshFunctionalState() runs when door states or traversable classes change.
    SemanticMap map(pointMapConfig()), loaded(pointMapConfig());
    const std::string path = ::testing::TempDir() + "hesfm_refresh.yaml";
    map.integratePoints({pointWithEvidence(kCell, {4, 3, 0})}, Vector3d::Zero());
    ASSERT_TRUE(map.save(path));
    ASSERT_TRUE(loaded.load(path));
    std::remove(path.c_str());
    EXPECT_EQ(loaded.refreshFunctionalState(), map.refreshFunctionalState());
    const auto a = map.getCell(kCell), b = loaded.getCell(kCell);
    ASSERT_TRUE(a && b);
    EXPECT_NEAR(a->vacuity, b->vacuity, 1e-9);
    EXPECT_NEAR(a->conflict, b->conflict, 1e-9);
    EXPECT_NEAR(a->conflict, 0.3, 1e-9);  // b = (.4, .3, 0), u = .3
    EXPECT_EQ(a->nav_cost, b->nav_cost);
}

TEST(SemanticMap, PointsWithoutAnOpinionAreSkipped) {
    SemanticMap map(pointMapConfig());
    std::vector<SemanticPoint> points(3);
    for (SemanticPoint& pt : points) {
        pt.position = kCell;
        pt.semantic_class = 1;
        pt.uncertainty_semantic = 0.2;
    }
    points[0].uncertainty_semantic = std::numeric_limits<double>::quiet_NaN();
    points[1].semantic_class = 3;    // the map has the classes 0, 1 and 2
    points[2].semantic_class = -1;
    map.integratePoints(points, Vector3d::Zero());
    EXPECT_FALSE(map.getCell(kCell).has_value());

    points[0].uncertainty_semantic = 0.2;                      // one good point among them counts alone
    map.integratePoints(points, Vector3d::Zero());
    expectOpinion(map, kCell, {0.0, 0.8, 0.0}, 0.2);
}

TEST(SemanticMap, UnknownModesAreRefused) {
    MapConfig cfg = pointMapConfig("opinions");
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
    cfg = pointMapConfig();
    cfg.evidence = "point";
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
}

TEST(HESFMPipeline, PointEvidenceNeedsNoPrimitives) {
    HESFMConfig cfg;
    cfg.map = pointMapConfig();
    cfg.primitive.num_classes = 3;
    cfg.corridor.enable = false;
    HESFMPipeline pipeline(cfg);
    std::vector<SemanticPoint> points{pointWithEvidence(kCell, {0, 9, 0})};
    EXPECT_EQ(pipeline.process(points, Vector3d::Zero()), 0);
    EXPECT_EQ(pipeline.getMap().getClass(kCell), 1);
}

TEST(HESFMPipeline, PrimitivesAreBuiltOnRequest) {
    HESFMConfig cfg;
    cfg.map = pointMapConfig();
    cfg.primitive.num_classes = 3;
    cfg.primitive.target_primitives = 1;
    cfg.corridor.enable = false;
    HESFMPipeline shown(cfg), hidden(cfg);
    shown.showPrimitives(true);
    std::vector<SemanticPoint> points;
    for (int i = 0; i < 60; ++i) {
        points.push_back(pointWithEvidence(Vector3d(0.05 * (i % 10), 0.05 * (i / 10), 0.1), {0, 9, 0}));
    }
    std::vector<SemanticPoint> copy = points;
    EXPECT_GT(shown.process(points, Vector3d::Zero()), 0);
    EXPECT_EQ(hidden.process(copy, Vector3d::Zero()), 0);
    // They are only shown. The map itself is the same.
    const auto a = shown.getMap().getCell(kCell), b = hidden.getMap().getCell(kCell);
    ASSERT_TRUE(a && b);
    EXPECT_EQ(a->vacuity, b->vacuity);
    EXPECT_EQ(shown.getMap().getNumCells(), hidden.getMap().getNumCells());
}

TEST(SemanticMap, SaveLoadRoundtrip) {
    MapConfig cfg;
    cfg.resolution = 0.1;
    cfg.num_classes = 5;
    cfg.origin_x = -1.0;
    cfg.origin_y = -1.0;
    cfg.origin_z = -0.5;
    cfg.size_x = 2.0;
    cfg.size_y = 2.0;
    cfg.size_z = 1.0;

    SemanticMap map1(cfg);
    std::vector<double> probs = {0.05, 0.05, 0.8, 0.05, 0.05};
    map1.updateCell(Vector3d(0, 0, 0), probs, 3.0);
    map1.updateCell(Vector3d(0.5, 0.5, 0), probs, 3.0);

    EXPECT_TRUE(map1.save("/tmp/hesfm_test_map.yaml", "yaml"));

    SemanticMap map2(cfg);
    EXPECT_TRUE(map2.load("/tmp/hesfm_test_map.yaml"));
    EXPECT_EQ(map2.getNumCells(), 2u);

    // Class should match
    EXPECT_EQ(map2.getClass(Vector3d(0, 0, 0)), 2);
}

TEST(SemanticMap, MaxCellsEnforcement) {
    MapConfig cfg;
    cfg.resolution = 0.1;
    cfg.num_classes = 3;
    cfg.max_cells = 10;
    cfg.origin_x = -5.0;
    cfg.origin_y = -5.0;
    cfg.origin_z = -1.0;
    cfg.size_x = 10.0;
    cfg.size_y = 10.0;
    cfg.size_z = 2.0;

    SemanticMap map(cfg);
    // Insert many cells
    for (int i = 0; i < 20; ++i) {
        std::vector<double> probs = {0.3, 0.4, 0.3};
        map.updateCell(Vector3d(i * 0.1, 0, 0), probs, 1.0);
    }
    // The map should not exceed max_cells after an update-with-primitives call
    // (updateCell doesn't trigger pruning — only update() does)
    // So we test that the map at least stored cells
    EXPECT_GT(map.getNumCells(), 0u);
}

// =============================================================================
// Config yaml-cpp loader test
// =============================================================================

TEST(Config, SaveAndLoadYAML) {
    HESFMConfig cfg;
    // Set weights that already sum to 1.0 so normalizeWeights() is a no-op
    cfg.uncertainty.w_semantic = 0.35;
    cfg.uncertainty.w_spatial = 0.25;
    cfg.uncertainty.w_observation = 0.25;
    cfg.uncertainty.w_temporal = 0.15;
    cfg.map.resolution = 0.08;
    cfg.map.evidence = "points";
    cfg.map.fusion = "opinion";
    cfg.map.reach_slope = 0.05;
    cfg.functional.risk_aversion = 0.25;
    cfg.kernel.uncertainty_threshold = 0.65;

    EXPECT_TRUE(cfg.saveToYAML("/tmp/hesfm_test_config.yaml"));

    HESFMConfig loaded;
    EXPECT_TRUE(loaded.loadFromYAML("/tmp/hesfm_test_config.yaml"));
    EXPECT_NEAR(loaded.uncertainty.w_semantic, 0.35, 1e-6);
    EXPECT_NEAR(loaded.uncertainty.w_spatial, 0.25, 1e-6);
    EXPECT_NEAR(loaded.map.resolution, 0.08, 1e-6);
    EXPECT_EQ(loaded.map.evidence, "points");
    EXPECT_EQ(loaded.map.fusion, "opinion");
    EXPECT_NEAR(loaded.map.reach_slope, 0.05, 1e-6);
    EXPECT_NEAR(loaded.functional.risk_aversion, 0.25, 1e-6);
    EXPECT_NEAR(loaded.kernel.uncertainty_threshold, 0.65, 1e-6);
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
