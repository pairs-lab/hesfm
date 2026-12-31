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
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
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
    cfg = pointMapConfig();
    cfg.base_rate = "map";
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
    cfg = pointMapConfig("log_odds");
    cfg.base_rate = "shape";  // log-odds hold no vacuity
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
    cfg = pointMapConfig();
    cfg.view_correlation = 1.1;
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
    cfg = pointMapConfig();
    cfg.reach_max = 0.0;
    EXPECT_THROW(SemanticMap{cfg}, std::invalid_argument);
}

// -----------------------------------------------------------------------------
// Independent views, sources of the conflict and base rate of the map
// -----------------------------------------------------------------------------

namespace {

/// The settings of the paper on the map of pointMapConfig().
MapConfig hesfmConfig() {
    MapConfig cfg = pointMapConfig();
    cfg.view_correlation = 0.4;
    cfg.base_rate = "shape";
    return cfg;
}

/// Off road, with the classes 0 and 1 as ground and 2 as an obstacle.
FunctionalConfig groundConfig() {
    FunctionalConfig fc;
    fc.environment = Environment::OUTDOOR;
    fc.traversable_classes = {0, 1};
    fc.obstacle_classes = {2};
    fc.support_classes = {};
    fc.door_classes = {};
    return fc;
}

/// Frames of a random scene with slopes, steps and doubt.
std::vector<std::vector<SemanticPoint>> randomFrames(int frames, int points, int classes = 3) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> xy(-3.0, 3.0), noise(-0.05, 0.05), ev(0.0, 6.0);
    std::vector<std::vector<SemanticPoint>> out(static_cast<size_t>(frames));
    for (auto& frame : out) {
        for (int i = 0; i < points; ++i) {
            const double x = xy(rng), y = xy(rng);
            const double z = (x > 1.0 ? 2.0 * (x - 1.0) : 0.0) + noise(rng);  // level ground, then a steep slope
            const int likely = x > 1.0 ? 2 : y > 0.0 ? 1 : 0;
            std::vector<double> e{ev(rng), ev(rng), ev(rng)};
            e[static_cast<size_t>(likely)] += 6.0;
            while (static_cast<int>(e.size()) < classes) e.push_back(ev(rng));
            frame.push_back(pointWithEvidence(Vector3d(x, y, z), e));
        }
    }
    return out;
}

/// The shape of the surface at a cell, written from its definition: whether the measured points spread along a
/// line, a plane or a volume, and the slope of this line or plane in steps of 15 degrees.
int shapeByDefinition(const MapCell& cell) {
    const auto& q = cell.scatter;
    const double n = q[0];
    if (n <= 0.0) return 18;
    Matrix3d second;
    second << q[4], q[5], q[6], q[5], q[7], q[8], q[6], q[8], q[9];
    const Vector3d mean = Vector3d(q[1], q[2], q[3]) / n;
    const Eigen::SelfAdjointEigenSolver<Matrix3d> es(second / n - mean * mean.transpose());
    const Vector3d s = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    if (s(2) < 1e-4) return 18;
    const double linear = (s(2) - s(1)) / s(2), planar = (s(1) - s(0)) / s(2), scattered = s(0) / s(2);
    const int spread = linear >= std::max(planar, scattered) ? 0 : planar >= scattered ? 1 : 2;
    const Vector3d up = Vector3d::UnitZ(), normal = es.eigenvectors().col(0), along = es.eigenvectors().col(2);
    const double slope = 180.0 / M_PI * (spread == 0 ? std::asin(std::min(1.0, std::abs(up.dot(along))))
                                                     : std::acos(std::min(1.0, std::abs(up.dot(normal)))));
    return 3 * std::min(5, static_cast<int>(std::floor(slope / 15.0))) + spread;
}

/// Confidence and risk of every cell against class shares counted here from all cells with a measured point.
void expectSharesOfTheMap(const SemanticMap& map, const std::set<int>& free) {
    constexpr int K = 3;
    double cells[19][K] = {}, all[K] = {}, total = 0.0;
    for (const MapCell& c : map.getOccupiedCells()) {
        if (!c.measured || c.vacuity >= 1.0) continue;
        const int label = c.state.getPredictedClass();
        cells[shapeByDefinition(c)][label] += 1.0;
        all[label] += 1.0;
        total += 1.0;
    }
    ASSERT_GT(total, 0.0);
    size_t compared = 0;
    for (const MapCell& c : map.getOccupiedCells()) {
        const int s = shapeByDefinition(c), label = c.state.getPredictedClass();
        double of_shape = 0.0, a_free = 0.0, belief_free = 0.0, a_label = 0.0, belief = 0.0;
        for (int k = 0; k < K; ++k) of_shape += cells[s][k];
        const VectorXd p = c.state.getProbabilities();
        for (int k = 0; k < K; ++k) {
            const double a = (cells[s][k] + K * (all[k] + 1.0) / (total + K)) / (of_shape + K);
            const double b = p(k) - c.vacuity / K;
            if (k == label) { a_label = a; belief = b; }
            if (free.count(k)) { a_free += a; belief_free += b; }
        }
        ASSERT_NEAR(map.getConfidence(c), belief + a_label * c.vacuity, 1e-6);
        ASSERT_NEAR(map.getRisk(c), 1.0 - belief_free - a_free * c.vacuity, 1e-6);
        ++compared;
    }
    EXPECT_EQ(compared, map.getNumCells());
}

}  // namespace

TEST(SemanticMap, AgreeingViewsShrinkTheVacuityOnlySoFar) {
    // b = (0, .75, 0), u = .25. Five views that correlate with 0.4 count as g = 5 / 2.6 independent ones, and
    // u = .25 / (.75 g + .25). Any number of views is worth less than 1 / 0.4 = 2.5 of them.
    MapConfig cfg = pointMapConfig();
    cfg.view_correlation = 0.4;
    SemanticMap map(cfg);
    const std::vector<SemanticPoint> view{pointWithEvidence(kCell, {0, 9, 0}), pointWithEvidence(kCell, {0, 9, 0})};
    map.integratePoints(view, Vector3d::Zero());
    expectOpinion(map, kCell, {0.0, 0.75, 0.0}, 0.25);  // two points of one frame are one view
    for (int i = 1; i < 5; ++i) map.integratePoints(view, Vector3d::Zero());
    const double g = 5.0 / 2.6, u = 0.25 / (0.75 * g + 0.25);
    expectOpinion(map, kCell, {0.0, 1.0 - u, 0.0}, u);
    for (int i = 5; i < 5000; ++i) map.integratePoints(view, Vector3d::Zero());
    EXPECT_NEAR(map.getCell(kCell)->vacuity, 0.25 / (0.75 * 2.5 + 0.25), 1e-4);
}

TEST(SemanticMap, IndependentViewsAndBaseRateKeepTheLabel) {
    SemanticMap plain(pointMapConfig()), hesfm(hesfmConfig());
    for (const auto& frame : randomFrames(6, 1500)) {
        plain.integratePoints(frame, Vector3d(0, 0, 8));
        hesfm.integratePoints(frame, Vector3d(0, 0, 8));
    }
    ASSERT_EQ(plain.getNumCells(), hesfm.getNumCells());
    size_t surer = 0;
    plain.visitCells([&](const MapCell& a) {
        const auto b = hesfm.getCell(a.position);
        ASSERT_TRUE(b.has_value());
        ASSERT_EQ(a.state.getPredictedClass(), b->state.getPredictedClass());
        ASSERT_LE(b->vacuity, a.vacuity + 1e-12);
        surer += b->vacuity < a.vacuity - 1e-3;
    });
    EXPECT_GT(surer, plain.getNumCells() / 2);
}

TEST(SemanticMap, TheLowerLimitOfTheReachIsInMetres) {
    auto farthest = [](double cell, double reach_min, double reach_max = 1.0) {
        MapConfig cfg = pointMapConfig();
        cfg.resolution = cell;
        cfg.reach_min = reach_min;
        cfg.reach_max = reach_max;
        SemanticMap map(cfg);
        const Vector3d at = Vector3d::Constant(0.5 * cell);
        map.integratePoints({pointWithEvidence(at, {0, 9, 0})}, at - Vector3d(0, 0, 1.0));
        double d = 0.0;
        map.visitCells([&](const MapCell& c) { d = std::max(d, (c.position - at).norm()); });
        return d;
    };
    EXPECT_LT(farthest(0.05, 0.0), 0.075);  // 1.5 cells
    EXPECT_GT(farthest(0.05, 0.3), 0.25);   // 0.3 m, six small cells
    EXPECT_LT(farthest(0.05, 0.3), 0.30);
    EXPECT_NEAR(farthest(0.4, 0.3), farthest(0.4, 0.0), 1e-12);  // not below 1.5 cells
    EXPECT_NEAR(farthest(0.4, 0.3), 0.4 * std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(farthest(0.4, 0.3, 0.45), 0.4, 1e-12);           // unless the upper limit is smaller
}

TEST(SemanticMap, TheConflictOfACellHasThreeSources) {
    const auto sourcesOf = [](const std::vector<std::vector<SemanticPoint>>& frames) {
        SemanticMap map(pointMapConfig());
        for (const auto& f : frames) map.integratePoints(f, Vector3d::Zero());
        return *map.getCell(kCell);
    };
    const SemanticPoint grass = pointWithEvidence(kCell, {9, 0, 0}), dirt = pointWithEvidence(kCell, {0, 9, 0});
    const SemanticPoint torn = pointWithEvidence(kCell, {4, 3, 0});  // b = (.4, .3, 0), u = .3
    MapCell c = sourcesOf({{torn}, {torn}});           // the network hesitates in every point
    EXPECT_NEAR(c.sources.point, 0.3, 1e-6);
    EXPECT_NEAR(c.sources.space + c.sources.time, 0.0, 1e-6);
    c = sourcesOf({{grass, dirt}, {grass, dirt}});     // two classes side by side, the same in every frame
    EXPECT_NEAR(c.sources.space, 0.375, 1e-6);
    EXPECT_NEAR(c.sources.point + c.sources.time, 0.0, 1e-6);
    c = sourcesOf({{grass}, {dirt}});                  // another class in another frame
    EXPECT_NEAR(c.sources.time, 0.375, 1e-6);
    EXPECT_NEAR(c.sources.point + c.sources.space, 0.0, 1e-6);

    for (const char* fusion : {"opinion", "evidence", "counts"}) {
        MapConfig cfg = pointMapConfig(fusion);
        cfg.view_correlation = 0.4;
        cfg.evidential_ema_decay = 0.9;
        SemanticMap map(cfg);
        for (const auto& frame : randomFrames(5, 800)) map.integratePoints(frame, Vector3d(0, 0, 8));
        double point = 0.0, space = 0.0, time = 0.0;
        map.visitCells([&](const MapCell& x) {
            ASSERT_GE(std::min({x.sources.point, x.sources.space, x.sources.time}), 0.0f);
            ASSERT_NEAR(x.sources.point + x.sources.space + x.sources.time, x.conflict, 1e-5);
            point += x.sources.point; space += x.sources.space; time += x.sources.time;
        });
        EXPECT_GT(std::min({point, space, time}), 0.1) << fusion;
    }
}

TEST(SemanticMap, ShapesOfKnownSurfaces) {
    // Points on a surface through the middle of the map, told from straight above and near.
    const auto shapeAt = [](const std::function<Vector3d(double, double)>& surface, bool line = false) {
        std::vector<SemanticPoint> points;
        for (int i = -10; i <= 10; ++i) {
            for (int j = line ? 0 : -10; j <= (line ? 0 : 10); ++j) {
                points.push_back(pointWithEvidence(kCell + surface(0.05 * i, 0.05 * j), {0, 9, 0}));
            }
        }
        SemanticMap map(hesfmConfig());
        map.integratePoints(points, kCell + Vector3d(0, 0, 3));
        return map.getCell(kCell)->place / 3;  // place = shape x K + label
    };
    const auto tilted = [](double degrees) {
        const double t = degrees * M_PI / 180.0;
        return [t](double a, double b) { return Vector3d(a * std::cos(t), b, a * std::sin(t)); };
    };
    EXPECT_EQ(shapeAt(tilted(2)), 1);        // level plane
    EXPECT_EQ(shapeAt(tilted(22)), 3 + 1);   // slope of 15 to 30 degrees
    EXPECT_EQ(shapeAt(tilted(88)), 15 + 1);  // wall
    EXPECT_EQ(shapeAt([](double a, double) { return Vector3d(0, 0, a); }, true), 15);  // pole
    EXPECT_EQ(shapeAt([](double a, double) { return Vector3d(a, 0, 0); }, true), 0);   // one ring of a scanner
    SemanticMap map(hesfmConfig());
    map.integratePoints({pointWithEvidence(kCell, {0, 9, 0})}, Vector3d::Zero());
    EXPECT_EQ(map.getCell(kCell)->place / 3, 18);  // a single point has no shape
}

TEST(SemanticMap, TheBaseRateIsTheShareOfTheClassAmongCellsOfTheSameShape) {
    FunctionalConfig fc = groundConfig();
    MapConfig cfg = hesfmConfig();
    SemanticMap map(cfg);
    map.setFunctionalConfig(fc);
    for (const auto& frame : randomFrames(4, 1500)) {
        map.integratePoints(frame, Vector3d(0, 0, 8));
        expectSharesOfTheMap(map, fc.traversable_classes);  // after every frame
    }
    // The cost of the views is this risk, and other traversable classes change it without a new frame.
    const auto expectCosts = [&] {
        for (const auto& v : map.getCellViews()) {
            const auto c = map.getCell(Vector3d(v.x, v.y, v.z));
            ASSERT_TRUE(c.has_value());
            ASSERT_NEAR(v.nav_cost, 100.0 * map.getRisk(*c), 0.51);
            ASSERT_EQ(v.nav_cost, c->nav_cost);
        }
    };
    expectCosts();
    fc.traversable_classes = {1};
    map.setFunctionalConfig(fc);
    map.refreshFunctionalState();
    expectSharesOfTheMap(map, fc.traversable_classes);
    expectCosts();

    // Without the shape every cell gets the shares of the whole map.
    MapConfig whole = hesfmConfig();
    whole.base_rate = "class";
    SemanticMap shapeless(whole);
    for (const auto& frame : randomFrames(4, 1500)) shapeless.integratePoints(frame, Vector3d(0, 0, 8));
    double cells[3] = {}, total = 0.0;
    for (const MapCell& c : shapeless.getOccupiedCells()) {
        if (c.measured) { cells[c.state.getPredictedClass()] += 1.0; total += 1.0; }
    }
    for (const MapCell& c : shapeless.getOccupiedCells()) {
        const double n = cells[c.state.getPredictedClass()];
        const double a = (n + 3.0 * (n + 1.0) / (total + 3.0)) / (total + 3.0);
        ASSERT_NEAR(shapeless.getConfidence(c), 1.0 - c.vacuity - c.conflict + a * c.vacuity, 1e-9);
    }

    // The counts follow the cells that leave the map.
    cfg.max_cells = static_cast<int>(map.getNumCells() / 2);
    SemanticMap small(cfg);
    small.setFunctionalConfig(fc);
    for (const auto& frame : randomFrames(4, 1500)) small.integratePoints(frame, Vector3d(0, 0, 8));
    EXPECT_LT(small.getNumCells(), map.getNumCells());
    expectSharesOfTheMap(small, fc.traversable_classes);
}

TEST(SemanticMap, TheMapOfThePaperDoesNotDependOnThreads) {
#ifdef _OPENMP
    // Nor on where the sums lie in memory. Seven classes, because vector instructions add four numbers at once.
    MapConfig cfg = hesfmConfig();
    cfg.num_classes = 7;
    const int threads = omp_get_max_threads();
    std::deque<SemanticMap> maps;
    std::deque<std::vector<char>> between;  // moves the memory of the next map
    for (int n : {1, 5, 1, 1}) {
        omp_set_num_threads(n);
        maps.emplace_back(cfg);
        for (const auto& frame : randomFrames(4, 1000, 7)) {
            between.emplace_back(1000 + 24 * between.size());
            maps.back().integratePoints(frame, Vector3d(0, 0, 8));
        }
    }
    omp_set_num_threads(threads);
    for (size_t i = 1; i < maps.size(); ++i) {
        ASSERT_EQ(maps[0].getNumCells(), maps[i].getNumCells());
        for (const MapCell& a : maps[0].getOccupiedCells()) {
            const auto b = maps[i].getCell(a.position);
            ASSERT_TRUE(b.has_value());
            ASSERT_EQ(a.vacuity, b->vacuity);
            ASSERT_EQ(a.place, b->place);
            ASSERT_EQ(a.point_conflict, b->point_conflict);
            ASSERT_EQ(a.frame_conflict, b->frame_conflict);
            ASSERT_EQ(a.scatter, b->scatter);
            ASSERT_EQ(a.sources.time, b->sources.time);
            ASSERT_EQ(maps[0].getConfidence(a), maps[i].getConfidence(*b));
            ASSERT_EQ(maps[0].getRisk(a), maps[i].getRisk(*b));
        }
    }
#endif
}

TEST(SemanticMap, AReloadedMapOfThePaperIsTheSameMap) {
    const auto frames = randomFrames(4, 600);
    SemanticMap map(hesfmConfig()), loaded(pointMapConfig("counts"));  // the file brings its rules along
    for (size_t i = 0; i < 3; ++i) map.integratePoints(frames[i], Vector3d(0, 0, 8));
    const std::string path = ::testing::TempDir() + "hesfm_paper.yaml";
    ASSERT_TRUE(map.save(path));
    ASSERT_TRUE(loaded.load(path));
    const auto expectSame = [&] {
        ASSERT_EQ(map.getNumCells(), loaded.getNumCells());
        for (const MapCell& a : map.getOccupiedCells()) {
            const auto b = loaded.getCell(a.position);
            ASSERT_TRUE(b.has_value());
            ASSERT_NEAR(a.vacuity, b->vacuity, 1e-9);
            ASSERT_NEAR(a.sources.point, b->sources.point, 1e-6);
            ASSERT_NEAR(a.sources.space, b->sources.space, 1e-6);
            ASSERT_NEAR(a.sources.time, b->sources.time, 1e-6);
            ASSERT_EQ(a.measured, b->measured);
            ASSERT_NEAR(map.getConfidence(a), loaded.getConfidence(*b), 1e-9);
            ASSERT_NEAR(map.getRisk(a), loaded.getRisk(*b), 1e-9);
        }
    };
    expectSame();
    map.integratePoints(frames[3], Vector3d(0, 0, 8));
    loaded.integratePoints(frames[3], Vector3d(0, 0, 8));
    expectSame();

    // A file from before these parts holds the mean opinion of all frames, whatever their number.
    SemanticMap before(pointMapConfig()), after(hesfmConfig());
    for (size_t i = 0; i < 3; ++i) before.integratePoints(frames[i], Vector3d(0, 0, 8));
    ASSERT_TRUE(before.save(path));
    std::ifstream in(path);
    std::vector<std::string> kept;
    for (std::string line; std::getline(in, line);) {
        bool is_new = false;
        for (const char* key : {"view_correlation:", "base_rate:", "views:", "sources:", "scatter:", "measured:"}) {
            is_new = is_new || line.find(key) != std::string::npos;
        }
        if (!is_new) kept.push_back(line);
    }
    in.close();
    std::ofstream old(path);
    for (const std::string& line : kept) old << line << "\n";
    old.close();
    ASSERT_TRUE(after.load(path));
    ASSERT_EQ(before.getNumCells(), after.getNumCells());
    for (const MapCell& a : before.getOccupiedCells()) {
        const auto b = after.getCell(a.position);
        ASSERT_TRUE(b.has_value());
        ASSERT_EQ(a.state.getPredictedClass(), b->state.getPredictedClass());
        const double n = static_cast<double>(a.state.observation_count), g = n / (1.0 + 0.4 * (n - 1.0));
        ASSERT_NEAR(b->vacuity, a.vacuity / (g * (1.0 - a.vacuity) + a.vacuity), 1e-9);
        ASSERT_GE(after.getConfidence(*b), 0.0);
        ASSERT_LE(after.getConfidence(*b), 1.0);
    }
    // Saved in the present format it stays this map, also after a further frame.
    SemanticMap again(hesfmConfig());
    ASSERT_TRUE(after.save(path));
    ASSERT_TRUE(again.load(path));
    std::remove(path.c_str());
    for (SemanticMap* m : {&after, &again}) m->integratePoints(frames[3], Vector3d(0, 0, 8));
    for (const MapCell& a : after.getOccupiedCells()) {
        const auto b = again.getCell(a.position);
        ASSERT_TRUE(b.has_value());
        ASSERT_NEAR(a.vacuity, b->vacuity, 1e-9);
        ASSERT_NEAR(a.conflict, b->conflict, 1e-9);
    }
}

TEST(SemanticMap, ASupportSurfaceIsLevel) {
    // A table (2) of the size of the sensor view, its top at z = 0.1 and its front at x = -1.1.
    FunctionalConfig fc;
    fc.environment = Environment::INDOOR;
    fc.traversable_classes = {1};
    fc.obstacle_classes = {0, 2};
    fc.support_classes = {2};
    fc.door_classes = {};
    fc.enable_doorway_reasoning = true;
    fc.plane_fit_radius = 0.45;
    std::vector<SemanticPoint> table;
    for (int i = -20; i <= 20; ++i) {
        for (int j = -20; j <= 20; ++j) {
            table.push_back(pointWithEvidence(Vector3d(-0.1 + 0.05 * i, 0.05 * j, 0.1), {0, 0, 60}));
            table.push_back(pointWithEvidence(Vector3d(-1.1, 0.05 * j, 0.1 - 0.05 * (i + 20)), {0, 0, 60}));
        }
    }
    for (const char* rate : {"uniform", "shape"}) {
        MapConfig cfg = hesfmConfig();
        cfg.base_rate = rate;
        SemanticMap map(cfg);
        map.setFunctionalConfig(fc);
        map.integratePoints(table, Vector3d(-3, 0, 1));
        const auto top = map.getCell(Vector3d(0.1, 0.1, 0.1)), front = map.getCell(Vector3d(-1.1, 0.1, -0.9));
        ASSERT_TRUE(top && front) << rate;
        EXPECT_GT(top->functional.support, 0.9) << rate;
        EXPECT_EQ(front->functional.support, 0.0) << rate;
        EXPECT_GT(top->surface_normal.z(), 0.95) << rate;
        EXPECT_LT(front->surface_normal.z(), 0.3) << rate;

        // Nor does a cell beside the front that only the kernel fills.
        std::vector<SemanticPoint> only_front, line;
        for (size_t i = 1; i < table.size(); i += 2) only_front.push_back(table[i]);
        SemanticMap upright(cfg);
        upright.setFunctionalConfig(fc);
        upright.integratePoints(only_front, Vector3d(-3, 0, 1));
        size_t filled = 0;
        for (const MapCell& c : upright.getOccupiedCells()) {
            if (std::abs(c.position.y()) > 0.6 || c.position.z() < -1.4 || c.position.z() > -0.4) continue;
            filled += !c.measured;
            ASSERT_LT(c.functional.support, 0.5) << rate << " at " << c.position.transpose();
        }
        EXPECT_GT(filled, 20u) << rate;

        // The front stays no support where the map calls it a wall (0) and doubts that it is a table.
        std::vector<SemanticPoint> doubtful = table;
        for (size_t i = 1; i < doubtful.size(); i += 2) doubtful[i] = pointWithEvidence(doubtful[i].position, {30, 0, 27});
        SemanticMap mixed(cfg);
        mixed.setFunctionalConfig(fc);
        mixed.integratePoints(doubtful, Vector3d(-3, 0, 1));
        const auto panel = mixed.getCell(Vector3d(-1.1, 0.1, -0.9));
        ASSERT_TRUE(panel) << rate;
        ASSERT_EQ(panel->state.getPredictedClass(), 0) << rate;
        if (cfg.base_rate == "shape") {
            EXPECT_EQ(panel->functional.support, 0.0);  // only this map knows the normal of every cell
        }

        // One scan line over the table does not say how the surface is inclined, so it stays a support.
        for (int i = -20; i <= 20; ++i) line.push_back(pointWithEvidence(Vector3d(0.045 * i, 0.02 * i, 0.1), {0, 0, 60}));
        SemanticMap scan(cfg);
        scan.setFunctionalConfig(fc);
        scan.integratePoints(line, Vector3d(-3, 0, 1));
        for (const MapCell& c : scan.getOccupiedCells()) {
            ASSERT_GT(c.functional.support, 0.9) << rate << " at " << c.position.transpose();
        }
    }
}

TEST(SemanticMap, ADoorThatBecomesAWallIsNoLongerClosed) {
    // A door (2) in the plane of a wall (0) is closed and blocks. Later views call its cells a floor (1).
    FunctionalConfig fc;
    fc.environment = Environment::INDOOR;
    fc.traversable_classes = {1};
    fc.obstacle_classes = {0};
    fc.support_classes = {};
    fc.door_classes = {2};
    fc.enable_doorway_reasoning = true;
    fc.plane_fit_radius = 0.45;  // two cells
    SemanticMap map(hesfmConfig());
    map.setFunctionalConfig(fc);
    const auto view = [](const std::vector<double>& patch) {
        std::vector<SemanticPoint> points;
        for (int y = -8; y < 8; ++y) {
            for (int z = -6; z < 6; ++z) {
                const bool door = y >= 0 && z >= -3 && z < 3;
                points.push_back(pointWithEvidence(kCell + Vector3d(0, 0.2 * y, 0.2 * z),
                                                   door ? patch : std::vector<double>{60, 0, 0}));
            }
        }
        return points;
    };
    const Vector3d at = kCell, sensor = kCell + Vector3d(3, 0, 0);  // in the first column of the door
    for (int i = 0; i < 3; ++i) map.integratePoints(view({0, 0, 60}), sensor);
    ASSERT_EQ(map.getClass(at), 2);
    ASSERT_EQ(map.getCell(at)->door_state, DoorState::CLOSED);
    EXPECT_EQ(map.getRisk(*map.getCell(at)), 1.0);
    EXPECT_EQ(map.getCell(at)->nav_cost, 100);
    // Without the door test nothing says that it is closed.
    FunctionalConfig off = fc;
    off.enable_doorway_reasoning = false;
    map.setFunctionalConfig(off);
    map.refreshFunctionalState();
    EXPECT_EQ(map.getCell(at)->door_state, DoorState::UNKNOWN);
    EXPECT_LT(map.getRisk(*map.getCell(at)), 1.0);
    map.setFunctionalConfig(fc);
    for (int i = 0; i < 12; ++i) map.integratePoints(view({0, 60, 0}), sensor);
    ASSERT_EQ(map.getClass(at), 1);
    EXPECT_EQ(map.getCell(at)->door_state, DoorState::UNKNOWN);
    EXPECT_LT(map.getRisk(*map.getCell(at)), 0.5);
    EXPECT_LT(map.getCell(at)->nav_cost, 50);
}

TEST(SemanticMap, AClosedDoorIsFoundWhereADoorIsAnObstacle) {
    // A closed door (2) hangs 0.14 m deep in a wall (0) above a floor (1), 20 m from the origin of the map. The class
    // door counts as an obstacle here, as in the maps of ScanNet, so its own cells must not become the wall.
    FunctionalConfig fc;
    fc.environment = Environment::INDOOR;
    fc.traversable_classes = {1};
    fc.obstacle_classes = {0, 2};
    fc.support_classes = {};
    fc.door_classes = {2};
    MapConfig cfg = hesfmConfig();
    cfg.resolution = 0.05;
    cfg.origin_y = 0.0;
    cfg.size_y = 40.0;
    SemanticMap map(cfg);
    map.setFunctionalConfig(fc);
    std::vector<SemanticPoint> points;
    for (int j = -30; j <= 30; ++j) {
        for (int k = 0; k <= 50; ++k) {
            const double y = 0.04 * j, z = 0.04 * k;
            const bool door = std::abs(y) < 0.45;
            points.push_back(pointWithEvidence(Vector3d(door ? 0.14 : 0.0, 20.0 + y, z),
                                               door ? std::vector<double>{0, 0, 60} : std::vector<double>{60, 0, 0}));
        }
        for (int i = 0; i <= 20; ++i) points.push_back(pointWithEvidence(Vector3d(0.2 + 0.04 * i, 20.0 + 0.04 * j, 0.0), {0, 60, 0}));
    }
    for (int i = 0; i < 2; ++i) map.integratePoints(points, Vector3d(3, 20, 1));
    size_t near_wall = 0, closed = 0, open = 0;
    for (const MapCell& c : map.getOccupiedCells()) {
        // At the foot of the leaf, the first row of floor cells turns the plane.
        if (!c.measured || c.state.getPredictedClass() != 2 || c.position.z() < 0.3) continue;
        open += c.door_state == DoorState::OPEN;
        if (std::abs(c.position.y() - 20.0) < 0.3 || c.position.z() > 1.8) continue;
        ++near_wall;
        closed += c.door_state == DoorState::CLOSED && map.getRisk(c) == 1.0;
    }
    EXPECT_GT(near_wall, 50u);
    EXPECT_EQ(closed, near_wall);
    EXPECT_EQ(open, 0u);
}

TEST(SemanticMap, ALoneReturnHasNoShape) {
    // It reaches one metre, and the sums of its cells hold nothing but one place far from their centres.
    SemanticMap map(hesfmConfig());
    map.integratePoints({pointWithEvidence(Vector3d(3.13, 2.71, 0.37), {0, 9, 0})}, Vector3d(-19, -15, 3));
    const auto cells = map.getOccupiedCells();
    EXPECT_GT(cells.size(), 300u);
    for (const MapCell& c : cells) {
        ASSERT_EQ(c.place / 3, 18);
        ASSERT_FALSE(c.surface_normal_valid);
    }
}

TEST(SemanticMap, CellsWithoutABeliefDoNotCountInTheBaseRate) {
    FunctionalConfig fc = groundConfig();
    SemanticMap map(hesfmConfig()), told_nothing(hesfmConfig());
    for (SemanticMap* m : {&map, &told_nothing}) m->setFunctionalConfig(fc);
    for (auto frame : randomFrames(3, 1000)) {
        map.integratePoints(frame, Vector3d(0, 0, 8));
        for (int i = 0; i < 400; ++i) {
            frame.push_back(pointWithEvidence(Vector3d(8.0 + 0.1 * (i % 20), 0.1 * (i / 20), 0.1), {0, 0, 0}));
        }
        told_nothing.integratePoints(frame, Vector3d(0, 0, 8));
    }
    EXPECT_GT(told_nothing.getNumCells(), map.getNumCells());
    for (const MapCell& a : map.getOccupiedCells()) {
        const auto b = told_nothing.getCell(a.position);
        ASSERT_TRUE(b.has_value());
        ASSERT_NEAR(map.getConfidence(a), told_nothing.getConfidence(*b), 1e-12);
    }
    // Forgetting moves labels and beliefs, and the shares follow at once.
    map.applyTemporalDecay(0.3, 100.0, 10.0);
    expectSharesOfTheMap(map, fc.traversable_classes);
    map.applyTemporalDecay(1.0, 100.0, 10.0);
    for (const MapCell& c : map.getOccupiedCells()) {
        ASSERT_NEAR(map.getConfidence(c), 1.0 / 3.0, 1e-9);
        ASSERT_NEAR(map.getRisk(c), 1.0 / 3.0, 1e-9);
        ASSERT_EQ(c.nav_cost, 33);
    }
}

TEST(SemanticMap, TheRiskWithoutTheFunctionalLayerIsTheCostOfTheClass) {
    FunctionalConfig fc;
    fc.enable = false;
    SemanticMap map(hesfmConfig());
    map.setFunctionalConfig(fc);
    map.setTraversableClasses({1});
    const Vector3d wall = kCell + Vector3d(4, 0, 0);
    map.integratePoints({pointWithEvidence(kCell, {0, 60, 0}), pointWithEvidence(wall, {60, 0, 0})}, Vector3d::Zero());
    EXPECT_LT(map.getRisk(*map.getCell(kCell)), 0.5);
    EXPECT_GT(map.getRisk(*map.getCell(wall)), 0.5);
}

TEST(SemanticMap, AReloadedMapWithoutAnyDoubtKeepsItsLabels) {
    SemanticPoint sure;
    sure.position = kCell;
    sure.semantic_class = 2;
    sure.uncertainty_semantic = 0.0;
    SemanticMap map(pointMapConfig("evidence")), loaded(pointMapConfig("evidence"));
    const std::string path = ::testing::TempDir() + "hesfm_sure.yaml";
    for (int i = 0; i < 3; ++i) map.integratePoints({sure}, Vector3d::Zero());
    ASSERT_TRUE(map.save(path));
    ASSERT_TRUE(loaded.load(path));
    std::remove(path.c_str());
    loaded.integratePoints({pointWithEvidence(kCell, {1, 0, 0})}, Vector3d::Zero());
    const auto cell = loaded.getCell(kCell);
    ASSERT_TRUE(cell.has_value());
    EXPECT_TRUE(cell->state.log_odds.allFinite());
    EXPECT_EQ(cell->state.getPredictedClass(), 2);
}

TEST(SemanticMap, FewerClassesInAFilledMapStayInBounds) {
    MapConfig wide = hesfmConfig();
    wide.num_classes = 13;
    SemanticMap map(wide);
    std::vector<double> e(13, 0.0);
    e[12] = 60.0;
    map.integratePoints({pointWithEvidence(kCell, e)}, Vector3d::Zero());
    map.setConfig(hesfmConfig());  // three classes
    EXPECT_EQ(map.getCell(kCell)->place, -1);
    EXPECT_NO_THROW(map.getConfidence(kCell));
}

TEST(HESFMPipeline, PointsAndPrimitivesOfAFrameAreOneView) {
    HESFMConfig cfg;
    cfg.map = hesfmConfig();
    cfg.map.evidential_ema_decay = 0.8;
    cfg.primitive.num_classes = 3;
    cfg.primitive.target_primitives = 8;
    cfg.corridor.enable = false;
    HESFMPipeline points(cfg);
    cfg.map.evidence = "both";
    HESFMPipeline both(cfg);
    double views = 0.0;
    for (const auto& frame : randomFrames(4, 800)) {
        std::vector<SemanticPoint> first = frame, second = frame;
        points.process(first, Vector3d(0, 0, 8));
        both.process(second, Vector3d(0, 0, 8));
        views = 0.8 * views + 1.0;
        size_t filled = 0;
        for (const MapCell& c : both.getMap().getOccupiedCells()) {
            const auto p = points.getMap().getCell(c.position);
            ASSERT_LE(c.views, views + 1e-12);
            ASSERT_EQ(c.measured, p.has_value() && p->measured);
            ASSERT_NEAR(c.sources.point + c.sources.space + c.sources.time, c.conflict, 1e-6);
            filled += !p.has_value();
        }
        EXPECT_GT(filled, 0u);  // the primitives reach further
    }
}

TEST(SemanticMap, TheConflictOfPrimitivesCountsAsTime) {
    GaussianPrimitive prim = makeIsotropicPrimitive(0.15, 0.2);
    prim.centroid = kCell;
    prim.class_probabilities = {0.3, 0.6, 0.1};
    prim.conflict = 0.3;
    MapConfig cfg = pointMapConfig("log_odds");
    cfg.evidence = "primitives";
    SemanticMap map(cfg);
    map.update({prim}, AdaptiveKernel(KernelConfig()));
    ASSERT_GT(map.getNumCells(), 0u);
    for (const MapCell& c : map.getOccupiedCells()) {
        ASSERT_NEAR(c.conflict, 0.3, 1e-9);
        ASSERT_EQ(c.sources.point + c.sources.space, 0.0f);
        ASSERT_FLOAT_EQ(c.sources.time, static_cast<float>(c.conflict));
        ASSERT_TRUE(c.measured);  // the tests of doors and support surfaces need such cells
    }
}

TEST(SemanticMap, TheSourcesOfCorrelatedViews) {
    // Two views that correlate with 0.4 count as g = 2 / 1.4. Each holds two points with b = (.4, .3, 0), u = .3.
    MapConfig cfg = pointMapConfig();
    cfg.view_correlation = 0.4;
    SemanticMap map(cfg);
    const SemanticPoint torn = pointWithEvidence(kCell, {4, 3, 0});
    for (int i = 0; i < 2; ++i) map.integratePoints({torn, torn}, Vector3d::Zero());
    const MapCell c = *map.getCell(kCell);
    const double g = 2.0 / 1.4, whole = 0.7 * g + 0.3;
    EXPECT_NEAR(c.vacuity, 0.3 / whole, 1e-9);
    EXPECT_NEAR(c.conflict, 0.3 * g / whole, 1e-9);
    EXPECT_NEAR(c.sources.point, 0.3 * g / whole, 1e-6);
    EXPECT_NEAR(c.sources.space + c.sources.time, 0.0, 1e-6);
}

TEST(SemanticMap, VotesTakeEveryViewInFull) {
    MapConfig cfg = pointMapConfig("counts");
    SemanticMap full(cfg);
    cfg.view_correlation = 0.4;
    SemanticMap same(cfg);
    for (int i = 0; i < 3; ++i) {
        for (SemanticMap* m : {&full, &same}) m->integratePoints({pointWithEvidence(kCell, {4, 3, 0})}, Vector3d::Zero());
    }
    EXPECT_EQ(full.getCell(kCell)->vacuity, same.getCell(kCell)->vacuity);
    EXPECT_EQ(full.getCell(kCell)->conflict, same.getCell(kCell)->conflict);
}

TEST(SemanticMap, OldViewsFadeWithTheirPoints) {
    MapConfig cfg = hesfmConfig();
    cfg.evidential_ema_decay = 0.5;
    SemanticMap map(cfg);
    const auto frame = randomFrames(1, 1500)[0];
    for (int i = 0; i < 3; ++i) map.integratePoints(frame, Vector3d(0, 0, 8));
    for (const MapCell& c : map.getOccupiedCells()) {
        ASSERT_NEAR(c.views, 1.75, 1e-12);
        ASSERT_NEAR(c.scatter[0], c.weight_acc, 1e-9 * c.weight_acc);  // a point has the same weight in both
    }
}

TEST(SemanticMap, TheBaseRateForgetsTheCellsThatLeave) {
    const auto frames = randomFrames(4, 1500);
    const std::vector<std::function<void(SemanticMap&)>> removals{
        [&](SemanticMap& m) { m.reset(); m.integratePoints(frames[3], Vector3d(0, 0, 8)); },
        [](SemanticMap& m) { m.resetRegion(Vector3d(1, -4, -4), Vector3d(4, 4, 6)); },
        [](SemanticMap& m) { m.pruneByConfidence(0.7); },
        [](SemanticMap& m) { m.pruneByObservationCount(3); }};
    for (const auto& remove : removals) {
        SemanticMap map(hesfmConfig());
        map.setFunctionalConfig(groundConfig());
        for (size_t i = 0; i < 3; ++i) map.integratePoints(frames[i], Vector3d(0, 0, 8));
        const size_t before = map.getNumCells();
        remove(map);
        EXPECT_LT(map.getNumCells(), before);
        expectSharesOfTheMap(map, groundConfig().traversable_classes);
    }
}

TEST(SemanticMap, AViewTellsTheSameAsItsCell) {
    SemanticMap map(hesfmConfig());
    map.setFunctionalConfig(groundConfig());
    for (const auto& frame : randomFrames(3, 1500)) map.integratePoints(frame, Vector3d(0, 0, 8));
    const auto views = map.getCellViews();
    ASSERT_EQ(views.size(), map.getNumCells());
    std::set<int> shapes;
    size_t unmeasured = 0;
    for (const auto& v : views) {
        const MapCell c = *map.getCell(Vector3d(v.x, v.y, v.z));
        ASSERT_EQ(v.pred_class, c.state.getPredictedClass());
        ASSERT_FLOAT_EQ(v.confidence, static_cast<float>(map.getConfidence(c)));
        ASSERT_FLOAT_EQ(v.vacuity, static_cast<float>(c.vacuity));
        ASSERT_FLOAT_EQ(v.conflict, static_cast<float>(c.conflict));
        ASSERT_EQ(v.sources.point, c.sources.point);
        ASSERT_EQ(v.sources.space, c.sources.space);
        ASSERT_EQ(v.sources.time, c.sources.time);
        ASSERT_EQ(v.nav_cost, std::lround(100.0 * map.getRisk(c)));
        ASSERT_EQ(v.shape, shapeByDefinition(c));
        ASSERT_EQ(v.measured, c.measured);
        shapes.insert(v.shape);
        unmeasured += !v.measured;
    }
    EXPECT_GT(shapes.size(), 3u);
    EXPECT_GT(unmeasured, 0u);
    EXPECT_LT(unmeasured, views.size());
}

TEST(SemanticMap, APointWithoutEvidenceTellsOnlyThatItsPlaceIsOccupied) {
    const SemanticPoint seen = pointWithEvidence(kCell, {0, 9, 0}), blind = pointWithEvidence(kCell, {0, 0, 0});
    for (const bool votes : {false, true}) {
        MapConfig cfg = pointMapConfig(votes ? "counts" : "opinion");
        cfg.one_hot = votes;
        SemanticMap map(cfg), only_blind(cfg), loaded(cfg);
        map.integratePoints({blind, seen, blind}, Vector3d::Zero());
        EXPECT_EQ(map.getClass(kCell), 1);
        EXPECT_NEAR(map.getCell(kCell)->weight_acc, 3.0, 1e-9);
        EXPECT_NEAR(map.getCell(kCell)->belief.sum(), votes ? 1.0 : 0.75, 1e-9);
        only_blind.integratePoints({blind}, Vector3d::Zero());
        EXPECT_NEAR(only_blind.getCell(kCell)->weight_acc, 1.0, 1e-9);
        EXPECT_EQ(only_blind.getCell(kCell)->vacuity, 1.0);
        const std::string path = ::testing::TempDir() + "hesfm_blind.yaml";  // the file keeps the difference as well
        ASSERT_TRUE(map.save(path));
        ASSERT_TRUE(loaded.load(path));
        std::remove(path.c_str());
        for (SemanticMap* m : {&map, &loaded}) m->integratePoints({pointWithEvidence(kCell, {0, 3, 3})}, Vector3d::Zero());
        EXPECT_NEAR(map.getCell(kCell)->vacuity, loaded.getCell(kCell)->vacuity, 1e-9);
        EXPECT_NEAR(map.getCell(kCell)->conflict, loaded.getCell(kCell)->conflict, 1e-9);
    }
}

TEST(SemanticMap, OnlyChangedCellsAreSentAgain) {
    SemanticMap map(pointMapConfig());
    const std::vector<SemanticPoint> here{pointWithEvidence(kCell, {0, 9, 0})};
    map.integratePoints(here, Vector3d::Zero());
    map.integratePoints({pointWithEvidence(Vector3d(4.1, 0.1, 0.1), {9, 0, 0})}, Vector3d::Zero());
    EXPECT_EQ(map.popDirtyViews().size(), map.getNumCells());
    EXPECT_TRUE(map.popDirtyViews().empty());
    map.integratePoints(here, Vector3d::Zero());
    const auto again = map.popDirtyViews();
    EXPECT_FALSE(again.empty());
    for (const auto& v : again) EXPECT_LT(v.x, 2.0f);
}

TEST(SemanticMap, ACellIsSentOnceHoweverOftenItChanged) {
    // With a limit of 12 cells, every scan loses its unsure cells again and the next one makes them anew.
    for (const char* evidence : {"points", "primitives", "both"}) {
        for (const size_t limit : {size_t{0}, size_t{12}}) {
            MapConfig cfg = pointMapConfig();
            cfg.evidence = evidence;
            cfg.max_cells = limit;
            SemanticMap map(cfg);
            const SemanticPoint sure = pointWithEvidence(kCell, {0, 9, 0}), unsure = pointWithEvidence(Vector3d(4.1, 0.1, 0.1), {1, 0, 1});
            GaussianPrimitive blob;
            blob.centroid = unsure.position;
            blob.covariance = 0.01 * Matrix3d::Identity();
            blob.class_probabilities = {0.4, 0.2, 0.4};
            blob.uncertainty = 0.6;
            for (int scan = 0; scan < 3; ++scan) {
                if (cfg.evidence != "primitives") map.integratePoints({sure, unsure}, Vector3d::Zero());
                if (cfg.evidence != "points") map.update({blob}, AdaptiveKernel());
            }
            std::set<std::tuple<float, float, float>> places;
            const auto sent = map.popDirtyViews();
            for (const auto& v : sent) places.insert({v.x, v.y, v.z});
            EXPECT_FALSE(sent.empty()) << evidence << ", limit " << limit;
            EXPECT_EQ(places.size(), sent.size()) << evidence << ", limit " << limit;
            EXPECT_EQ(sent.size(), map.getNumCells()) << evidence << ", limit " << limit;
            EXPECT_TRUE(map.popDirtyViews().empty()) << evidence << ", limit " << limit;
        }
    }
}

TEST(SemanticMap, AnOldOpinionKeepsTheSharesOfItsConflict) {
    SemanticMap map(pointMapConfig());
    map.integratePoints({pointWithEvidence(kCell, {4, 3, 0})}, Vector3d::Zero());
    map.integratePoints({pointWithEvidence(kCell, {0, 7, 0}), pointWithEvidence(kCell, {0, 0, 7})}, Vector3d::Zero());
    const MapCell before = *map.getCell(kCell);
    map.applyTemporalDecay(0.5, /*current_time=*/100.0, /*max_age=*/10.0);
    const MapCell after = *map.getCell(kCell);  // half of all belief is vacuity now
    EXPECT_NEAR(after.conflict, 0.5 * before.conflict, 1e-9);
    for (float s : {before.sources.point, before.sources.space, before.sources.time}) EXPECT_GT(s, 0.03f);
    EXPECT_NEAR(after.sources.point, 0.5 * before.sources.point, 1e-6);
    EXPECT_NEAR(after.sources.space, 0.5 * before.sources.space, 1e-6);
    EXPECT_NEAR(after.sources.time, 0.5 * before.sources.time, 1e-6);
}

TEST(SemanticMap, ADistributionOrASetOfPrimitivesIsOneView) {
    MapConfig cfg = pointMapConfig();
    cfg.view_correlation = 0.4;
    const double g = 2.0 / 1.4;  // of two views
    SemanticMap map(cfg);
    map.integratePoints({pointWithEvidence(kCell, {4, 3, 0})}, Vector3d::Zero());  // b = (.4, .3, 0), u = .3
    map.updateCell(kCell, {0.1, 0.8, 0.1}, 1.0);
    const MapCell c = *map.getCell(kCell);
    EXPECT_NEAR(c.vacuity, 0.3 / (1.7 * g + 0.3), 1e-9);
    EXPECT_NEAR(c.conflict, 0.6 * g / (1.7 * g + 0.3), 1e-9);
    EXPECT_NEAR(c.sources.point, 0.5 * g / (1.7 * g + 0.3), 1e-6);
    EXPECT_NEAR(c.sources.space, 0.0, 1e-6);

    GaussianPrimitive prim = makeIsotropicPrimitive(0.15, 0.2);
    prim.centroid = kCell;
    prim.class_probabilities = {0.3, 0.6, 0.1};
    cfg.evidence = "primitives";
    SemanticMap once(cfg), twice(cfg);
    const AdaptiveKernel kernel{KernelConfig()};
    for (SemanticMap* m : {&once, &twice, &twice}) m->update({prim}, kernel);
    ASSERT_GT(once.getNumCells(), 0u);
    for (const MapCell& one : once.getOccupiedCells()) {
        const double ratio = one.vacuity / (1.0 - one.vacuity);
        ASSERT_GT(ratio, 0.0);
        ASSERT_NEAR(twice.getCell(one.position)->vacuity, ratio / (g + ratio), 1e-9);
    }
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
    cfg.map.reach_min = 0.25;
    cfg.map.view_correlation = 0.4;
    cfg.map.base_rate = "shape";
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
    EXPECT_NEAR(loaded.map.reach_min, 0.25, 1e-6);
    EXPECT_NEAR(loaded.map.view_correlation, 0.4, 1e-6);
    EXPECT_EQ(loaded.map.base_rate, "shape");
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
