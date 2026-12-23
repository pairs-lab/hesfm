/**
 * @file test_helix_utility.cpp
 * @brief Unit tests for the HELIX seven-term viewpoint utility: the sparse
 *        evidential map view (HelixMapView) and every utility term of
 *        HelixUtility, evaluated on synthetic walls and blocks; exact ray
 *        casting, the pinhole frustum, the sensor mount and the
 *        occupancy-aware semantics on a ray-carved box room; the per-cell
 *        frame count of the live mapper (HelixFrameCounter, num_obs).
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/helix_frame_counter.h"
#include "hesfm/helix_occupancy.h"
#include "hesfm/helix_utility.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace hesfm;

namespace {

HelixMapView::Key key(int x, int y, int z) {
    HelixMapView::Key k;
    k.x = x;
    k.y = y;
    k.z = z;
    return k;
}

HelixCell makeCell(int cls, float confidence, float vacuity, float conflict,
                   int nav_cost) {
    HelixCell c;
    c.pred_class = static_cast<int8_t>(cls);
    c.confidence = confidence;
    c.vacuity = vacuity;
    c.conflict = conflict;
    c.nav_cost = static_cast<int8_t>(nav_cost);
    return c;
}

/// Pose at (x,y,z) with the boresight (+X axis) yawed by @p yaw about Z.
Eigen::Isometry3d poseAt(double x, double y, double z, double yaw = 0.0) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translate(Eigen::Vector3d(x, y, z));
    T.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
    return T;
}

/**
 * @brief Fill a wall slab perpendicular to X at @p x_plane spanning
 *        [y_min, y_max] x [z_min, z_max] with copies of @p prototype.
 *
 * The slab is @p thickness_voxels voxels thick (towards +X) so marching
 * rays cannot tunnel through it, and is built from voxel-key centers so
 * it is contiguous regardless of the keying convention.
 */
void buildWall(HelixMapView& view, double x_plane, double y_min, double y_max,
               double z_min, double z_max, const HelixCell& prototype,
               int thickness_voxels = 3) {
    const HelixMapView::Key lo = view.keyOf(Eigen::Vector3d(x_plane, y_min, z_min));
    const HelixMapView::Key hi = view.keyOf(Eigen::Vector3d(x_plane, y_max, z_max));
    for (int ix = 0; ix < thickness_voxels; ++ix) {
        for (int iy = lo.y; iy <= hi.y; ++iy) {
            for (int iz = lo.z; iz <= hi.z; ++iz) {
                view.upsert(view.centerOf(key(lo.x + ix, iy, iz)), prototype);
            }
        }
    }
}

/// Fill the axis-aligned box [min_corner, max_corner] with @p prototype.
void buildBox(HelixMapView& view, const Eigen::Vector3d& min_corner,
              const Eigen::Vector3d& max_corner, const HelixCell& prototype) {
    const HelixMapView::Key lo = view.keyOf(min_corner);
    const HelixMapView::Key hi = view.keyOf(max_corner);
    for (int ix = lo.x; ix <= hi.x; ++ix) {
        for (int iy = lo.y; iy <= hi.y; ++iy) {
            for (int iz = lo.z; iz <= hi.z; ++iz) {
                view.upsert(view.centerOf(key(ix, iy, iz)), prototype);
            }
        }
    }
}

std::set<std::tuple<int, int, int>> keySetOf(const HelixMapView& view,
                                             const std::vector<Eigen::Vector3d>& pts) {
    std::set<std::tuple<int, int, int>> s;
    for (const auto& p : pts) {
        const HelixMapView::Key k = view.keyOf(p);
        s.insert(std::make_tuple(k.x, k.y, k.z));
    }
    return s;
}

}  // namespace

// ===========================================================================
// HelixMapView
// ===========================================================================

TEST(HelixMapView, MapViewRoundtrip) {
    HelixMapView view(0.1);
    EXPECT_NEAR(view.resolution(), 0.1, 1e-12);

    // keyOf / centerOf consistency: the center maps back to the same key
    // and lies within half a voxel of the original position.
    const Eigen::Vector3d p(0.234, -0.067, 1.512);
    const HelixMapView::Key k = view.keyOf(p);
    const Eigen::Vector3d c = view.centerOf(k);
    EXPECT_TRUE(view.keyOf(c) == k);
    EXPECT_LE((c - p).cwiseAbs().maxCoeff(), 0.05 + 1e-9);

    // Unknown before insertion.
    EXPECT_TRUE(view.isUnknown(p));
    EXPECT_EQ(view.at(p), nullptr);
    EXPECT_EQ(view.size(), 0u);

    // upsert + at: every field round-trips, by position and by key.
    view.upsert(p, makeCell(3, 0.8f, 0.2f, 0.1f, 10));
    ASSERT_NE(view.at(p), nullptr);
    EXPECT_EQ(view.at(p)->pred_class, 3);
    EXPECT_NEAR(view.at(p)->confidence, 0.8f, 1e-6);
    EXPECT_NEAR(view.at(p)->vacuity, 0.2f, 1e-6);
    EXPECT_NEAR(view.at(p)->conflict, 0.1f, 1e-6);
    EXPECT_EQ(view.at(p)->nav_cost, 10);
    EXPECT_EQ(view.at(k), view.at(p));
    EXPECT_FALSE(view.isUnknown(p));
    EXPECT_TRUE(view.isUnknown(Eigen::Vector3d(5.0, 5.0, 5.0)));

    // Upsert overwrites in place.
    view.upsert(p, makeCell(7, 0.5f, 0.5f, 0.0f, 99));
    EXPECT_EQ(view.at(p)->pred_class, 7);
    EXPECT_EQ(view.size(), 1u);

    // Distinct keys never alias: permuted index triples stay distinct cells.
    HelixMapView v2(0.1);
    const HelixMapView::Key ka = key(1, 2, 3);
    const HelixMapView::Key kb = key(3, 2, 1);
    v2.upsert(v2.centerOf(ka), makeCell(1, 0.9f, 0.1f, 0.0f, 0));
    v2.upsert(v2.centerOf(kb), makeCell(2, 0.4f, 0.6f, 0.2f, 100));
    EXPECT_EQ(v2.size(), 2u);
    ASSERT_NE(v2.at(ka), nullptr);
    ASSERT_NE(v2.at(kb), nullptr);
    EXPECT_NE(v2.at(ka), v2.at(kb));
    EXPECT_EQ(v2.at(ka)->pred_class, 1);
    EXPECT_EQ(v2.at(kb)->pred_class, 2);

    // Lethal-occupancy test.
    EXPECT_TRUE(v2.isObstacle(makeCell(0, 0.9f, 0.1f, 0.0f, 100)));
    EXPECT_TRUE(v2.isObstacle(makeCell(0, 0.9f, 0.1f, 0.0f, 90)));
    EXPECT_FALSE(v2.isObstacle(makeCell(1, 0.9f, 0.1f, 0.0f, 0)));

    // clear() forgets everything.
    v2.clear();
    EXPECT_EQ(v2.size(), 0u);
    EXPECT_TRUE(v2.isUnknown(v2.centerOf(ka)));
}

TEST(HelixMapView, ClassFrequencyAndVacuity) {
    HelixMapView view(0.1);
    // 8 voxels of class 0 (vacuity 0.8) + 2 voxels of class 1 (vacuity 0.1).
    for (int i = 0; i < 8; ++i) {
        view.upsert(view.centerOf(key(i, 0, 0)), makeCell(0, 0.9f, 0.8f, 0.0f, 0));
    }
    for (int i = 0; i < 2; ++i) {
        view.upsert(view.centerOf(key(i, 5, 0)), makeCell(1, 0.9f, 0.1f, 0.0f, 0));
    }
    view.finalize();

    EXPECT_EQ(view.size(), 10u);
    EXPECT_NEAR(view.classFrequency(0), 0.8, 1e-12);
    EXPECT_NEAR(view.classFrequency(1), 0.2, 1e-12);
    EXPECT_NEAR(view.classFrequency(7), 0.0, 1e-12);   // unseen class

    // Total epistemic mass = 8 * 0.8 + 2 * 0.1.
    EXPECT_NEAR(view.totalVacuity(), 6.6, 1e-5);

    // High-vacuity query picks exactly the eight uncertain voxels.
    EXPECT_EQ(view.highVacuityCells(0.5).size(), 8u);
}

TEST(HelixMapView, FrontierDetection) {
    HelixMapView view(0.1);
    const HelixCell free_cell = makeCell(1, 0.9f, 0.1f, 0.0f, 0);
    const HelixCell blocked = makeCell(0, 0.9f, 0.1f, 0.0f, 80);

    // 11x11 traversable floor at z-index 0, padded above and below by
    // observed non-traversable layers so interior floor cells have all
    // six face neighbours observed.
    for (int ix = -5; ix <= 5; ++ix) {
        for (int iy = -5; iy <= 5; ++iy) {
            view.upsert(view.centerOf(key(ix, iy, 0)), free_cell);
            view.upsert(view.centerOf(key(ix, iy, 1)), blocked);
            view.upsert(view.centerOf(key(ix, iy, -1)), blocked);
        }
    }
    view.finalize();

    const auto frontiers = keySetOf(view, view.frontierCells(50));

    // Only the floor perimeter is a frontier: 11*4 - 4 = 40 cells.
    EXPECT_EQ(frontiers.size(), 40u);
    // Fully surrounded interior cells are NOT frontiers.
    EXPECT_EQ(frontiers.count(std::make_tuple(0, 0, 0)), 0u);
    EXPECT_EQ(frontiers.count(std::make_tuple(2, -3, 0)), 0u);
    // Edge and corner cells ARE frontiers.
    EXPECT_EQ(frontiers.count(std::make_tuple(5, 0, 0)), 1u);
    EXPECT_EQ(frontiers.count(std::make_tuple(-5, -5, 0)), 1u);
    // Non-traversable padding never qualifies, observed or not.
    EXPECT_EQ(frontiers.count(std::make_tuple(0, 0, 1)), 0u);

    // A lone traversable voxel (all six neighbours unobserved) is a frontier.
    HelixMapView lone(0.1);
    lone.upsert(lone.centerOf(key(0, 0, 0)), free_cell);
    lone.finalize();
    EXPECT_EQ(lone.frontierCells(50).size(), 1u);
}

// ===========================================================================
// Gain terms (IG, SN, TR, UR)
// ===========================================================================

TEST(HelixUtility, InformationGainPrefersVacuity) {
    HelixMapView view(0.1);
    // Two walls, each ~1 m in front of its viewpoint: high vacuity towards
    // +X, low vacuity towards -X. Both cover the whole frustum cross-section.
    buildWall(view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.5f, 0.9f, 0.0f, 100));
    buildWall(view, -1.3, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.5f, 0.1f, 0.0f, 100));
    view.finalize();

    HelixUtility util{HelixUtilityConfig()};
    const Eigen::Isometry3d vp_hi = poseAt(0.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d vp_lo = poseAt(0.0, 0.0, 0.0, M_PI);

    const double ig_hi = util.informationGain(util.castRays(view, vp_hi));
    const double ig_lo = util.informationGain(util.castRays(view, vp_lo));

    EXPECT_GE(ig_hi, 0.0);
    EXPECT_LE(ig_hi, 1.0);
    EXPECT_GE(ig_lo, 0.0);
    EXPECT_LE(ig_lo, 1.0);
    // The high-vacuity wall is the (much) more informative view.
    EXPECT_GT(ig_hi, ig_lo);
    EXPECT_GT(ig_hi, 0.5);
    EXPECT_LT(ig_lo, 0.5);
}

TEST(HelixUtility, SemanticNoveltyUnknownSpace) {
    HelixUtility util{HelixUtilityConfig()};

    // Facing completely unmapped space: every ray is unknown -> SN == 1.
    HelixMapView empty(0.1);
    empty.finalize();
    const double sn_empty =
        util.semanticNovelty(util.castRays(empty, poseAt(0, 0, 0)), empty);
    EXPECT_NEAR(sn_empty, 1.0, 1e-9);

    // One map: dominant-class wall towards +X, rare-class wall towards -X,
    // plus out-of-view class-0 ballast far below to skew the histogram.
    HelixMapView view(0.1);
    buildWall(view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.8f, 0.2f, 0.0f, 100));
    buildWall(view, -1.3, -1.5, 1.5, -1.0, 1.0, makeCell(1, 0.8f, 0.2f, 0.0f, 100));
    buildBox(view, Eigen::Vector3d(-2.5, -2.5, -5.1), Eigen::Vector3d(2.5, 2.5, -5.0),
             makeCell(0, 0.8f, 0.2f, 0.0f, 100));
    view.finalize();

    const double sn_dominant =
        util.semanticNovelty(util.castRays(view, poseAt(0, 0, 0, 0.0)), view);
    const double sn_rare =
        util.semanticNovelty(util.castRays(view, poseAt(0, 0, 0, M_PI)), view);

    // A dense, already-common wall is far less novel than unknown space.
    EXPECT_LT(sn_dominant, 0.6);
    EXPECT_LT(sn_dominant, sn_empty);
    // A rare class in the map scores higher than the dominant one.
    EXPECT_GT(sn_rare, sn_dominant);
    EXPECT_GE(sn_rare, 0.0);
    EXPECT_LE(sn_rare, 1.0);
}

TEST(HelixUtility, TaskRelevanceAntiConfirmation) {
    HelixUtilityConfig cfg;
    cfg.task_relevance.assign(13, 0.0);
    cfg.task_relevance[2] = 1.0;  // only class 2 is task relevant
    HelixUtility util(cfg);

    // Same class-2 wall geometry, opposite epistemic states.
    HelixMapView confident(0.1);
    buildWall(confident, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(2, 0.9f, 0.1f, 0.0f, 50));
    confident.finalize();

    HelixMapView uncertain(0.1);
    buildWall(uncertain, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(2, 0.1f, 0.9f, 0.0f, 50));
    uncertain.finalize();

    const Eigen::Isometry3d vp = poseAt(0, 0, 0);
    const double tr_confident = util.taskRelevance(util.castRays(confident, vp));
    const double tr_uncertain = util.taskRelevance(util.castRays(uncertain, vp));

    EXPECT_GE(tr_confident, 0.0);
    EXPECT_LE(tr_uncertain, 1.0);
    // No confirmation bias: a well-confirmed relevant object stops paying.
    EXPECT_LT(tr_confident, tr_uncertain);
    EXPECT_LT(tr_confident, 0.3);
    EXPECT_GT(tr_uncertain, 0.5);
}

TEST(HelixUtility, UncertaintyReductionBounds) {
    // High-vacuity wall in front of the viewpoint.
    HelixMapView view(0.1);
    buildWall(view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.5f, 0.9f, 0.0f, 100));
    view.finalize();
    const Eigen::Isometry3d vp = poseAt(0, 0, 0);

    HelixUtilityConfig cfg;  // obs_decay = 0.9, vacuity_min = 0.05
    HelixUtility util(cfg);
    const double ur = util.uncertaintyReduction(util.castRays(view, vp), view);
    EXPECT_GT(ur, 0.0);
    EXPECT_LE(ur, 1.0);

    // Visible cells already at the sensor vacuity floor -> nothing to gain.
    // (0.25 is exact in binary, so kappa - kappa_min is exactly zero.)
    HelixUtilityConfig cfg_floor;
    cfg_floor.vacuity_min = 0.25;
    HelixUtility util_floor(cfg_floor);
    HelixMapView floor_view(0.1);
    buildWall(floor_view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.5f, 0.25f, 0.0f, 100));
    floor_view.finalize();
    const double ur_floor =
        util_floor.uncertaintyReduction(util_floor.castRays(floor_view, vp), floor_view);
    EXPECT_NEAR(ur_floor, 0.0, 1e-12);

    // UR scales linearly with (1 - obs_decay): gamma 0.8 gains twice as
    // much per observation as gamma 0.9.
    HelixUtilityConfig cfg_fast = cfg;
    cfg_fast.obs_decay = 0.8;
    HelixUtility util_fast(cfg_fast);
    const double ur_fast =
        util_fast.uncertaintyReduction(util_fast.castRays(view, vp), view);
    EXPECT_NEAR(ur_fast, 2.0 * ur, 1e-9);
}

// ===========================================================================
// Cost terms (MC, Risk, C3D)
// ===========================================================================

TEST(HelixUtility, MotionCostMonotonic) {
    HelixUtility util{HelixUtilityConfig()};  // d_max=10, l_yaw=0.2, l_alt=0.3, h_max=2
    const Eigen::Isometry3d robot = Eigen::Isometry3d::Identity();

    // Same pose -> zero cost.
    EXPECT_NEAR(util.motionCost(robot, robot), 0.0, 1e-12);

    // Pure translation: MC = d / d_max.
    const double mc_near = util.motionCost(poseAt(2.0, 0.0, 0.0), robot);
    const double mc_far = util.motionCost(poseAt(4.0, 0.0, 0.0), robot);
    EXPECT_NEAR(mc_near, 0.2, 1e-6);
    EXPECT_GT(mc_far, mc_near);

    // A yaw flip adds cost on top of the same translation.
    const double mc_yaw = util.motionCost(poseAt(2.0, 0.0, 0.0, 0.9 * M_PI), robot);
    EXPECT_GT(mc_yaw, mc_near);

    // An altitude change adds cost beyond its Euclidean contribution alone.
    const double mc_alt = util.motionCost(poseAt(2.0, 0.0, 1.0), robot);
    EXPECT_GT(mc_alt, mc_near);

    // Clamped to 1 for unreachable goals.
    EXPECT_NEAR(util.motionCost(poseAt(1000.0, 0.0, 0.0), robot), 1.0, 1e-12);
}

TEST(HelixUtility, CollisionRiskNearObstacle) {
    HelixUtilityConfig cfg;  // clearance 0.5, unknown_risk 0.5
    HelixUtility util(cfg);

    HelixMapView view(0.1);
    // Observed free block around the robot, lethal wall slab at x ~ 2.0.
    buildBox(view, Eigen::Vector3d(-0.7, -0.7, -0.7), Eigen::Vector3d(0.7, 0.7, 0.7),
             makeCell(1, 0.9f, 0.1f, 0.0f, 0));
    buildWall(view, 2.0, -1.0, 1.0, -1.0, 1.0, makeCell(0, 0.9f, 0.1f, 0.0f, 100));
    view.finalize();

    const Eigen::Vector3d robot(-0.45, 0.05, 0.05);

    // Goal adjacent to the lethal wall: the clearance ball touches nav_cost
    // 100 voxels, so the max-rho component saturates.
    const double risk_near =
        util.collisionRisk(view, Eigen::Vector3d(1.75, 0.05, 0.05), robot);
    // Goal inside well-observed free space, far from the wall.
    const double risk_far =
        util.collisionRisk(view, Eigen::Vector3d(0.05, 0.05, 0.05), robot);

    EXPECT_GT(risk_near, risk_far);
    EXPECT_GE(risk_near, 0.5);
    EXPECT_LE(risk_near, 1.0 + 1e-9);
    EXPECT_LT(risk_far, 0.25);

    // Entirely unmapped region: rho == unknown_risk everywhere.
    const double risk_unknown = util.collisionRisk(
        view, Eigen::Vector3d(50.05, 50.05, 50.05), Eigen::Vector3d(49.05, 50.05, 50.05));
    EXPECT_NEAR(risk_unknown, cfg.unknown_risk, 1e-3);
}

TEST(HelixUtility, Costmap3DValues) {
    HelixUtilityConfig cfg;  // robot_radius 0.3, unknown_risk 0.5
    HelixUtility util(cfg);

    HelixMapView view(0.1);
    // Lethal block around the origin, free block around (5,0,0); both are
    // wide enough (0.45 m half-extent) to contain the whole body ball.
    buildBox(view, Eigen::Vector3d(-0.45, -0.45, -0.45), Eigen::Vector3d(0.45, 0.45, 0.45),
             makeCell(0, 0.9f, 0.1f, 0.0f, 100));
    buildBox(view, Eigen::Vector3d(4.55, -0.45, -0.45), Eigen::Vector3d(5.45, 0.45, 0.45),
             makeCell(1, 0.9f, 0.1f, 0.0f, 0));
    view.finalize();

    const double c3d_lethal = util.costmap3D(view, Eigen::Vector3d(0.05, 0.05, 0.05));
    const double c3d_free = util.costmap3D(view, Eigen::Vector3d(5.05, 0.05, 0.05));
    const double c3d_unknown = util.costmap3D(view, Eigen::Vector3d(20.05, 0.05, 0.05));

    EXPECT_NEAR(c3d_lethal, 1.0, 1e-6);
    EXPECT_NEAR(c3d_free, 0.0, 1e-6);
    EXPECT_NEAR(c3d_unknown, cfg.unknown_risk, 1e-6);
}

// ===========================================================================
// Total utility composition
// ===========================================================================

TEST(HelixUtility, TotalUtilityComposition) {
    // A mixed scene: free space around the robot, uncertain lethal wall ahead.
    HelixMapView view(0.1);
    buildBox(view, Eigen::Vector3d(-0.5, -0.5, -0.5), Eigen::Vector3d(0.5, 0.5, 0.5),
             makeCell(1, 0.8f, 0.2f, 0.0f, 0));
    buildWall(view, 1.5, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.6f, 0.6f, 0.1f, 100));
    view.finalize();

    const Eigen::Isometry3d robot = poseAt(-0.25, 0.05, 0.05);
    const Eigen::Isometry3d vp = poseAt(0.05, 0.05, 0.05, 0.3);

    // All weights zero -> total is exactly zero, whatever the terms are.
    HelixUtilityConfig cfg_zero;
    cfg_zero.weights.w_ig = 0.0;
    cfg_zero.weights.w_sn = 0.0;
    cfg_zero.weights.w_tr = 0.0;
    cfg_zero.weights.w_ur = 0.0;
    cfg_zero.weights.w_mc = 0.0;
    cfg_zero.weights.w_risk = 0.0;
    cfg_zero.weights.w_3d = 0.0;
    HelixUtility util_zero(cfg_zero);
    EXPECT_NEAR(util_zero.evaluate(view, vp, robot).total, 0.0, 1e-12);

    // Default weights: the published total must equal the manual
    // recombination of the per-term breakdown.
    HelixUtilityConfig cfg;
    HelixUtility util(cfg);
    const HelixTerms t = util.evaluate(view, vp, robot);
    const HelixWeights& w = cfg.weights;
    const double expected = w.w_ig * t.ig + w.w_sn * t.sn + w.w_tr * t.tr +
                            w.w_ur * t.ur - w.w_mc * t.mc - w.w_risk * t.risk -
                            w.w_3d * t.c3d;
    EXPECT_NEAR(t.total, expected, 1e-9);

    // And every term respects its documented [0,1] normalization.
    EXPECT_GE(t.ig, 0.0);   EXPECT_LE(t.ig, 1.0);
    EXPECT_GE(t.sn, 0.0);   EXPECT_LE(t.sn, 1.0);
    EXPECT_GE(t.tr, 0.0);   EXPECT_LE(t.tr, 1.0);
    EXPECT_GE(t.ur, 0.0);   EXPECT_LE(t.ur, 1.0);
    EXPECT_GE(t.mc, 0.0);   EXPECT_LE(t.mc, 1.0);
    EXPECT_GE(t.risk, 0.0); EXPECT_LE(t.risk, 1.0);
    EXPECT_GE(t.c3d, 0.0);  EXPECT_LE(t.c3d, 1.0);
}

// ===========================================================================
// Exact ray casting, pinhole frustum, sensor mount
// ===========================================================================

TEST(HelixRayCasting, DiagonalThinWallNoTunnelling) {
    // One-voxel-thick wall rotated 45 deg about Z (the line x + y = 2 m),
    // one voxel per 0.05 m step along the line: an 8-connected barrier with
    // no gap for a face-connected voxel walk. Fixed-step marching skipped
    // over it. z uses voxel centres so that no layer is lost to rounding.
    const double res = 0.05;
    HelixMapView view(res);
    for (int i = -200; i <= 200; ++i) {
        for (int iz = -30; iz <= 30; ++iz) {
            const double s = i * res;
            view.upsert(Eigen::Vector3d(1.0 + s / std::sqrt(2.0), 1.0 - s / std::sqrt(2.0),
                                        (iz + 0.5) * res),
                        makeCell(0, 0.9f, 0.5f, 0.0f, 68));
        }
    }
    view.finalize();
    ASSERT_EQ(view.size() % 61u, 0u);  // all 61 z layers are present

    HelixUtility util{HelixUtilityConfig()};
    const double yaws[3] = {M_PI / 4 - 0.3, M_PI / 4, M_PI / 4 + 0.3};
    const Eigen::Vector3d origins[2] = {Eigen::Vector3d(0.0, 0.0, 0.0),
                                        Eigen::Vector3d(0.013, -0.027, 0.031)};
    for (const auto& o : origins) {
        for (double yaw : yaws) {
            const auto rays = util.castRays(view, poseAt(o.x(), o.y(), o.z(), yaw));
            EXPECT_EQ(rays.num_rays, 256);
            EXPECT_EQ(rays.num_unknown, 0) << "rays tunnelled at yaw " << yaw;
            EXPECT_EQ(rays.hits.size(), 256u);
            EXPECT_EQ(rays.num_blocked, 0);
            EXPECT_EQ(rays.num_free, 0);
        }
    }
}

TEST(HelixRayCasting, OwnVoxelIsSkipped) {
    HelixMapView view(0.1);
    // An observed cell exactly where the sensor is, and a wall 1 m ahead.
    view.upsert(Eigen::Vector3d(0.05, 0.05, 0.05), makeCell(3, 0.9f, 0.9f, 0.0f, 100));
    buildWall(view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.5f, 0.2f, 0.0f, 100), 1);
    view.finalize();

    HelixUtility util{HelixUtilityConfig()};
    const auto rays = util.castRays(view, poseAt(0.05, 0.05, 0.05));
    ASSERT_EQ(rays.hits.size(), 256u);
    for (const auto& hit : rays.hits) {
        EXPECT_FALSE(hit.key == key(0, 0, 0));
        EXPECT_EQ(hit.key.x, 10);
        EXPECT_EQ(hit.cell.pred_class, 0);
    }
}

TEST(HelixRayCasting, FrustumIsPinhole) {
    HelixSensorModel models[2];
    models[1].fov_h = 2.0;
    models[1].fov_v = 1.5;
    models[1].num_rays = 500;

    for (const auto& sensor : models) {
        const auto rays = HelixUtility::frustumRays(sensor);
        ASSERT_EQ(rays.size(), static_cast<size_t>(sensor.num_rays));
        const double half_w = std::tan(0.5 * sensor.fov_h);
        const double half_h = std::tan(0.5 * sensor.fov_v);

        int outside = 0;
        double max_y = 0.0, max_z = 0.0, sum_y = 0.0, sum_z = 0.0;
        for (const auto& d : rays) {
            EXPECT_NEAR(d.norm(), 1.0, 1e-12);
            EXPECT_GT(d.x(), 0.0);
            const double y = d.y() / d.x();
            const double z = d.z() / d.x();
            if (std::fabs(y) > half_w + 1e-12 || std::fabs(z) > half_h + 1e-12) {
                ++outside;
            }
            max_y = std::max(max_y, std::fabs(y));
            max_z = std::max(max_z, std::fabs(z));
            sum_y += y;
            sum_z += z;
        }
        // Every ray is inside the frustum, and the lattice fills it evenly.
        EXPECT_EQ(outside, 0);
        EXPECT_GT(max_y, 0.97 * half_w);
        EXPECT_GT(max_z, 0.97 * half_h);
        EXPECT_NEAR(sum_y / rays.size(), 0.0, 0.02 * half_w);
        EXPECT_NEAR(sum_z / rays.size(), 0.0, 0.02 * half_h);

        // Golden-ratio lattice: ray i sits at (frac(i / phi), (i + 0.5) / N)
        // of the image-plane rectangle.
        const double inv_phi = 2.0 / (1.0 + std::sqrt(5.0));
        for (int i : {0, 1, 2, 17, sensor.num_rays - 1}) {
            const double u = i * inv_phi - std::floor(i * inv_phi);
            const double w = (i + 0.5) / sensor.num_rays;
            EXPECT_NEAR(rays[i].y() / rays[i].x(), (2.0 * u - 1.0) * half_w, 1e-9);
            EXPECT_NEAR(rays[i].z() / rays[i].x(), (2.0 * w - 1.0) * half_h, 1e-9);
        }
    }

    EXPECT_TRUE(HelixUtility::frustumRays([] {
        HelixSensorModel s;
        s.num_rays = 0;
        return s;
    }()).empty());
}

TEST(HelixRayCasting, SensorMountPose) {
    HelixSensorModel sensor;
    EXPECT_EQ(sensor.mount_pitch_down, 0.0);
    EXPECT_TRUE(sensor.mount_offset.isZero());

    // Default mount: the sensor pose is the viewpoint.
    const Eigen::Isometry3d vp = poseAt(1.0, 2.0, 3.0, M_PI / 2);
    EXPECT_TRUE(HelixUtility::sensorPose(sensor, vp).isApprox(vp, 1e-12));

    // Positive pitch tilts the boresight below the horizon, in the heading
    // plane; the offset is expressed in the body frame.
    sensor.mount_pitch_down = 20.0 * M_PI / 180.0;
    sensor.mount_offset = Eigen::Vector3d(0.1, 0.0, -0.05);
    const Eigen::Isometry3d sp = HelixUtility::sensorPose(sensor, vp);
    const Eigen::Vector3d boresight = sp.rotation() * Eigen::Vector3d::UnitX();
    EXPECT_NEAR(boresight.x(), 0.0, 1e-12);
    EXPECT_NEAR(boresight.y(), std::cos(sensor.mount_pitch_down), 1e-12);
    EXPECT_NEAR(boresight.z(), -std::sin(sensor.mount_pitch_down), 1e-12);
    // Body +X is world +Y at yaw 90 deg.
    EXPECT_NEAR((sp.translation() - Eigen::Vector3d(1.0, 2.1, 2.95)).norm(), 0.0, 1e-12);
    // Pitch is about the body +Y axis, which the mount leaves in place.
    EXPECT_NEAR((sp.rotation() * Eigen::Vector3d::UnitY() -
                 vp.rotation() * Eigen::Vector3d::UnitY()).norm(), 0.0, 1e-12);
}

TEST(HelixRayCasting, FloorPatchNeedsMountPitch) {
    // Floor patch right below and ahead of a camera flying at 1.25 m:
    // x in [0.3, 1.0], y in [-0.5, 0.5], one voxel thick at z = 0.
    HelixMapView view(0.1);
    buildBox(view, Eigen::Vector3d(0.35, -0.45, 0.05), Eigen::Vector3d(0.95, 0.45, 0.05),
             makeCell(1, 0.9f, 0.4f, 0.0f, 5));
    view.finalize();
    const Eigen::Isometry3d vp = poseAt(0.05, 0.05, 1.25);

    // Level camera: the lowest ray (29 deg down) reaches the floor about
    // 2.1 m ahead, past the patch. Nothing is hit.
    HelixUtilityConfig level;
    HelixUtility util_level(level);
    EXPECT_EQ(util_level.castRays(view, vp).hits.size(), 0u);
    EXPECT_EQ(util_level.castRays(view, vp).num_unknown, 256);

    // Camera pitched 45 deg down: the patch is in view.
    HelixUtilityConfig pitched;
    pitched.sensor.mount_pitch_down = M_PI / 4;
    HelixUtility util_pitched(pitched);
    const auto rays = util_pitched.castRays(view, vp);
    EXPECT_GT(rays.hits.size(), 20u);
    for (const auto& hit : rays.hits) {
        EXPECT_EQ(hit.key.z, 0);
        EXPECT_GE(hit.key.x, 3);
        EXPECT_LE(hit.key.x, 9);
    }
    EXPECT_EQ(static_cast<int>(rays.hits.size()) + rays.num_unknown, 256);

    // Pitching up instead sees nothing.
    HelixUtilityConfig up;
    up.sensor.mount_pitch_down = -M_PI / 4;
    EXPECT_EQ(HelixUtility(up).castRays(view, vp).hits.size(), 0u);

    // A level camera mounted 1 m lower on the body sees the patch too.
    HelixUtilityConfig low;
    low.sensor.mount_offset = Eigen::Vector3d(0.0, 0.0, -1.0);
    EXPECT_GT(HelixUtility(low).castRays(view, vp).hits.size(), 0u);
}

// ===========================================================================
// Occupancy-aware semantics (free-space layer)
// ===========================================================================

namespace {

// Box room, interior [-2, 2] x [-2, 2] x [0, 2.4] m, carved by one depth
// scan from its centre. At 0.1 m: interior voxels ix, iy in [-20, 19],
// iz in [0, 23]; wall layers ix = 20 / -21, iy = 20 / -21, iz = -1 / 24.
// Optional door in the +X wall: iy in [-5, 4], iz in [0, 19].
const Eigen::Vector3d kRoomCentre(0.05, 0.05, 1.25);

void carveRoom(HelixOccupancy& occ, bool with_door) {
    const double half = 2.0, height = 2.4, skin = 1e-3, spacing = 0.05;
    std::vector<Eigen::Vector3d> hits, no_returns;
    const auto add = [&](const Eigen::Vector3d& p) {
        const bool door = p.x() > half && std::fabs(p.y()) < 0.5 && p.z() < 2.0;
        if (!(with_door && door)) {
            hits.push_back(p);
        }
    };
    for (int i = 0; i < 80; ++i) {
        const double u = -half + (i + 0.5) * spacing;
        for (int j = 0; j < 48; ++j) {
            const double z = (j + 0.5) * spacing;
            add(Eigen::Vector3d(half + skin, u, z));
            add(Eigen::Vector3d(-half - skin, u, z));
            add(Eigen::Vector3d(u, half + skin, z));
            add(Eigen::Vector3d(u, -half - skin, z));
        }
        for (int j = 0; j < 80; ++j) {
            const double v = -half + (j + 0.5) * spacing;
            add(Eigen::Vector3d(u, v, -skin));
            add(Eigen::Vector3d(u, v, height + skin));
        }
    }
    if (with_door) {
        for (int i = 0; i < 50; ++i) {
            for (int j = 0; j < 100; ++j) {
                no_returns.push_back(Eigen::Vector3d(half + skin, -0.5 + (i + 0.5) * 0.02,
                                                     (j + 0.5) * 0.02) - kRoomCentre);
            }
        }
    }
    occ.integrateScan(kRoomCentre, hits, no_returns, 4.5);
}

/// HESFM cells on the +X wall only (the mapper has "seen" just that wall).
void addEastWallCells(HelixMapView& view, bool with_door, const HelixCell& prototype) {
    for (int iy = -20; iy <= 19; ++iy) {
        for (int iz = 0; iz <= 23; ++iz) {
            const bool door = iy >= -5 && iy <= 4 && iz <= 19;
            if (!(with_door && door)) {
                view.upsert(view.centerOf(key(20, iy, iz)), prototype);
            }
        }
    }
}

int classSum(const HelixUtility::RayStats& rays) {
    return static_cast<int>(rays.hits.size()) + rays.num_unknown + rays.num_blocked +
           rays.num_free;
}

}  // namespace

TEST(HelixOccupancyAware, FourRayClasses) {
    HelixOccupancy closed, open;
    carveRoom(closed, false);
    carveRoom(open, true);
    HelixMapView view(0.1), view_door(0.1);
    addEastWallCells(view, false, makeCell(0, 0.6f, 0.5f, 0.0f, 68));
    addEastWallCells(view_door, true, makeCell(0, 0.6f, 0.5f, 0.0f, 68));
    view.finalize();
    view_door.finalize();

    HelixUtility util{HelixUtilityConfig()};
    const Eigen::Isometry3d east = poseAt(0.05, 0.05, 1.25, 0.0);
    const Eigen::Isometry3d west = poseAt(0.05, 0.05, 1.25, M_PI);

    // HIT: facing the wall that carries HESFM cells.
    auto rays = util.castRays(view, east, &closed);
    EXPECT_EQ(rays.hits.size(), 256u);
    EXPECT_EQ(rays.num_unknown, 0);
    EXPECT_EQ(rays.num_blocked, 0);
    EXPECT_EQ(rays.num_free, 0);
    for (const auto& hit : rays.hits) {
        EXPECT_EQ(hit.key.x, 20);
    }

    // BLOCKED: facing a wall the free-space layer knows but HESFM does not.
    rays = util.castRays(view, west, &closed);
    EXPECT_EQ(rays.hits.size(), 0u);
    EXPECT_EQ(rays.num_blocked, 256);
    EXPECT_EQ(rays.num_unknown, 0);
    EXPECT_EQ(rays.num_free, 0);
    // The legacy semantics call the same rays unknown.
    EXPECT_EQ(util.castRays(view, west).num_unknown, 256);
    EXPECT_EQ(util.castRays(view, west, nullptr).num_blocked, 0);

    // FREE: a 1 m sensor inside the 4 m room sees only known-free air.
    HelixUtilityConfig short_cfg;
    short_cfg.sensor.range = 1.0;
    HelixUtility util_short(short_cfg);
    rays = util_short.castRays(view, west, &closed);
    EXPECT_EQ(rays.num_free, 256);
    EXPECT_EQ(rays.hits.size(), 0u);
    EXPECT_EQ(rays.num_unknown, 0);
    EXPECT_EQ(rays.num_blocked, 0);
    // Free rays count in N only: no novelty, no gain. Legacy: all novel.
    EXPECT_NEAR(util_short.semanticNovelty(rays, view), 0.0, 1e-12);
    EXPECT_NEAR(util_short.informationGain(rays), 0.0, 1e-12);
    EXPECT_NEAR(util_short.taskRelevance(rays), 0.0, 1e-12);
    EXPECT_NEAR(util_short.semanticNovelty(util_short.castRays(view, west), view), 1.0, 1e-12);

    // UNKNOWN: standing in the doorway, every ray leaves the carved space.
    const Eigen::Isometry3d doorway = poseAt(1.85, 0.05, 1.25, 0.0);
    rays = util.castRays(view_door, doorway, &open);
    EXPECT_EQ(rays.num_unknown, 256);
    EXPECT_EQ(rays.hits.size(), 0u);
    EXPECT_EQ(rays.num_blocked, 0);
    EXPECT_EQ(rays.num_free, 0);
    EXPECT_NEAR(util.semanticNovelty(rays, view_door), 1.0, 1e-12);

    // Mixed views from the room centre: wall hits around the door, and the
    // rays through the door depend on the sensor range. The space behind
    // the door was carved out to 4.5 m from this very point.
    // 6 m sensor: the door rays leave the carved space -> unknown.
    HelixUtilityConfig long_cfg;
    long_cfg.sensor.range = 6.0;
    HelixUtility util_long(long_cfg);
    rays = util_long.castRays(view_door, east, &open);
    EXPECT_GT(rays.hits.size(), 0u);
    EXPECT_GT(rays.num_unknown, 0);
    EXPECT_EQ(rays.num_blocked, 0);
    EXPECT_EQ(rays.num_free, 0);
    EXPECT_EQ(classSum(rays), rays.num_rays);
    // SN uses |R_u| = the unknown-ray count: here f_0 = 1, so the hits add 0.
    EXPECT_NEAR(util_long.semanticNovelty(rays, view_door),
                static_cast<double>(rays.num_unknown) / rays.num_rays, 1e-12);
    const int door_rays = rays.num_unknown;
    // 3 m sensor: the same door rays end in carved free air -> free, and
    // they no longer count as novelty. The legacy rule still calls them
    // unknown.
    HelixUtilityConfig mid_cfg;
    mid_cfg.sensor.range = 3.0;
    HelixUtility util_mid(mid_cfg);
    rays = util_mid.castRays(view_door, east, &open);
    EXPECT_EQ(rays.num_free, door_rays);
    EXPECT_EQ(rays.num_unknown, 0);
    EXPECT_EQ(rays.num_blocked, 0);
    EXPECT_EQ(classSum(rays), rays.num_rays);
    EXPECT_NEAR(util_mid.semanticNovelty(rays, view_door), 0.0, 1e-12);
    EXPECT_EQ(util_mid.castRays(view_door, east).num_unknown, door_rays);

    // Every viewpoint keeps the invariant, with and without the layer.
    for (double yaw : {0.0, 0.7, 1.6, 2.4, M_PI, -2.0, -0.9}) {
        const Eigen::Isometry3d vp = poseAt(0.45, -0.35, 1.15, yaw);
        EXPECT_EQ(classSum(util.castRays(view_door, vp, &open)), 256);
        const auto legacy = util.castRays(view_door, vp);
        EXPECT_EQ(classSum(legacy), 256);
        EXPECT_EQ(legacy.num_blocked + legacy.num_free, 0);
    }
}

TEST(HelixOccupancyAware, HesfmCellBeatsFreeSpace) {
    HelixOccupancy occ;
    carveRoom(occ, false);
    // A slab of HESFM cells in air the free-space layer calls FREE (kernel
    // splat around a surface, or an object the carving saw through).
    HelixMapView view(0.1);
    for (int iy = -20; iy <= 19; ++iy) {
        for (int iz = 0; iz <= 23; ++iz) {
            view.upsert(view.centerOf(key(10, iy, iz)), makeCell(2, 0.7f, 0.3f, 0.0f, 40));
        }
    }
    view.finalize();
    ASSERT_TRUE(occ.isFree(key(10, 0, 12)));

    HelixUtility util{HelixUtilityConfig()};
    const auto rays = util.castRays(view, poseAt(0.05, 0.05, 1.25), &occ);
    ASSERT_EQ(rays.hits.size(), 256u);
    for (const auto& hit : rays.hits) {
        EXPECT_EQ(hit.key.x, 10);
    }
    // The same precedence holds for the point risk.
    EXPECT_NEAR(util.pointRisk(view, view.centerOf(key(10, 0, 12)), &occ), 0.4, 1e-12);
}

TEST(HelixOccupancyAware, PointRisk) {
    HelixOccupancy occ;
    carveRoom(occ, false);
    HelixMapView view(0.1);
    addEastWallCells(view, false, makeCell(0, 0.9f, 0.1f, 0.0f, 68));
    // Two cells floating in free air: one costed, one without a cost.
    view.upsert(Eigen::Vector3d(0.55, 1.05, 0.55), makeCell(4, 0.9f, 0.1f, 0.0f, 30));
    view.upsert(Eigen::Vector3d(0.55, 1.05, 0.75), makeCell(-1, 0.0f, 1.0f, 0.0f, -1));
    view.finalize();

    HelixUtilityConfig cfg;  // clearance 0.5, robot_radius 0.3, unknown_risk 0.5
    HelixUtility util(cfg);

    // rho: free air 0, occupied 1, never-seen space rho_u, HESFM cell cost/100.
    EXPECT_EQ(util.pointRisk(view, kRoomCentre, &occ), 0.0);
    EXPECT_EQ(util.pointRisk(view, Eigen::Vector3d(-2.05, 0.05, 1.25), &occ), 1.0);
    EXPECT_EQ(util.pointRisk(view, Eigen::Vector3d(0.05, 0.05, -0.05), &occ), 1.0);
    EXPECT_EQ(util.pointRisk(view, Eigen::Vector3d(3.05, 3.05, 1.25), &occ), cfg.unknown_risk);
    EXPECT_NEAR(util.pointRisk(view, Eigen::Vector3d(2.05, 0.05, 1.25), &occ), 0.68, 1e-12);
    EXPECT_NEAR(util.pointRisk(view, Eigen::Vector3d(0.55, 1.05, 0.55), &occ), 0.30, 1e-12);
    EXPECT_EQ(util.pointRisk(view, Eigen::Vector3d(0.55, 1.05, 0.75), &occ), cfg.unknown_risk);
    // Legacy semantics: everything without a cell is rho_u.
    EXPECT_EQ(util.pointRisk(view, kRoomCentre), cfg.unknown_risk);
    EXPECT_EQ(util.pointRisk(view, Eigen::Vector3d(-2.05, 0.05, 1.25), nullptr),
              cfg.unknown_risk);

    // Known-free air: Risk = 0 and C3D = 0 (legacy: 0.5 and 0.5).
    const Eigen::Vector3d air(-0.55, -0.55, 1.25);
    EXPECT_NEAR(util.collisionRisk(view, air, kRoomCentre, &occ), 0.0, 1e-12);
    EXPECT_NEAR(util.costmap3D(view, air, &occ), 0.0, 1e-12);
    EXPECT_NEAR(util.collisionRisk(view, air, kRoomCentre), cfg.unknown_risk, 1e-12);
    EXPECT_NEAR(util.costmap3D(view, air), cfg.unknown_risk, 1e-12);

    // Next to an occupied wall voxel (no HESFM cell there): the clearance
    // ball reaches rho = 1 and the free approach path adds nothing, so
    // Risk = 0.7 * 1 + 0.3 * 0.
    const Eigen::Vector3d by_wall(-1.75, 0.05, 1.25);
    EXPECT_NEAR(util.collisionRisk(view, by_wall, kRoomCentre, &occ), 0.7, 1e-12);
    // C3D: mean over the body ball, part of which is inside the wall.
    const double c3d_wall = util.costmap3D(view, Eigen::Vector3d(-1.85, 0.05, 1.25), &occ);
    EXPECT_GT(c3d_wall, 0.0);
    EXPECT_LT(c3d_wall, 0.5);
    // Inside the wall the body ball is mostly occupied or unknown.
    EXPECT_GT(util.costmap3D(view, Eigen::Vector3d(-2.05, 0.05, 1.25), &occ), c3d_wall);

    // evaluate() passes the layer to Risk and C3D.
    const HelixTerms with_occ =
        util.evaluate(view, poseAt(air.x(), air.y(), air.z()), poseAt(0.05, 0.05, 1.25), &occ);
    EXPECT_NEAR(with_occ.risk, 0.0, 1e-12);
    EXPECT_NEAR(with_occ.c3d, 0.0, 1e-12);
    const HelixTerms legacy =
        util.evaluate(view, poseAt(air.x(), air.y(), air.z()), poseAt(0.05, 0.05, 1.25));
    EXPECT_NEAR(legacy.risk, cfg.unknown_risk, 1e-12);
    EXPECT_NEAR(legacy.c3d, cfg.unknown_risk, 1e-12);
}

TEST(HelixOccupancyAware, ViewpointValid) {
    HelixOccupancy occ;
    carveRoom(occ, false);
    HelixMapView view(0.1);
    addEastWallCells(view, false, makeCell(0, 0.9f, 0.1f, 0.0f, 68));
    view.finalize();

    HelixUtilityConfig cfg;  // robot_radius 0.3, ANY_CELL, unknown not allowed
    EXPECT_EQ(cfg.body_collision, HelixBodyCollision::ANY_CELL);
    EXPECT_FALSE(cfg.allow_unknown_viewpoint);
    HelixUtility util(cfg);

    // Carved free air: valid.
    EXPECT_TRUE(util.viewpointValid(view, &occ, kRoomCentre));
    EXPECT_TRUE(util.viewpointValid(view, &occ, Eigen::Vector3d(-1.05, 1.05, 0.65)));

    // Inside a wall: invalid, whether HESFM stores the wall (+X) or only
    // the free-space layer does (-X).
    EXPECT_FALSE(util.viewpointValid(view, &occ, Eigen::Vector3d(2.05, 0.05, 1.25)));
    EXPECT_FALSE(util.viewpointValid(view, &occ, Eigen::Vector3d(-2.05, 0.05, 1.25)));
    EXPECT_FALSE(util.viewpointValid(view, nullptr, Eigen::Vector3d(2.05, 0.05, 1.25)));

    // Unknown space: invalid, unless explicitly allowed.
    const Eigen::Vector3d outside(3.05, 3.05, 1.25);
    EXPECT_FALSE(util.viewpointValid(view, &occ, outside));
    HelixUtilityConfig lenient = cfg;
    lenient.allow_unknown_viewpoint = true;
    HelixUtility util_lenient(lenient);
    EXPECT_TRUE(util_lenient.viewpointValid(view, &occ, outside));
    // ... but never inside an occupied voxel.
    EXPECT_FALSE(util_lenient.viewpointValid(view, &occ, Eigen::Vector3d(-2.05, 0.05, 1.25)));
    // Without a free-space layer only the stored cells count.
    EXPECT_TRUE(util.viewpointValid(view, nullptr, outside));

    // The body ball (0.3 m) must clear the walls: 0.15 m from the wall face
    // is too close, 0.35 m is fine. Same for both kinds of wall.
    EXPECT_FALSE(util.viewpointValid(view, &occ, Eigen::Vector3d(1.85, 0.05, 1.25)));
    EXPECT_TRUE(util.viewpointValid(view, &occ, Eigen::Vector3d(1.65, 0.05, 1.25)));
    EXPECT_FALSE(util.viewpointValid(view, &occ, Eigen::Vector3d(-1.85, 0.05, 1.25)));
    EXPECT_TRUE(util.viewpointValid(view, &occ, Eigen::Vector3d(-1.65, 0.05, 1.25)));
    // Floor: 0.25 m above it is too low, 0.35 m is fine.
    EXPECT_FALSE(util.viewpointValid(view, &occ, Eigen::Vector3d(0.05, 0.05, 0.25)));
    EXPECT_TRUE(util.viewpointValid(view, &occ, Eigen::Vector3d(0.05, 0.05, 0.35)));

    // Non-finite positions are invalid.
    EXPECT_FALSE(util.viewpointValid(
        view, &occ, Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0)));
}

TEST(HelixOccupancyAware, ViewpointValidBodyCollisionModes) {
    // Surface-only checks (no free-space layer).
    HelixMapView view(0.1);
    view.upsert(view.centerOf(key(5, 0, 0)), makeCell(1, 0.9f, 0.1f, 0.0f, 10));  // x in [0.5, 0.6)
    view.finalize();

    HelixUtilityConfig any_cfg;  // ANY_CELL, robot_radius 0.3
    HelixUtility any(any_cfg);
    HelixUtilityConfig lethal_cfg;
    lethal_cfg.body_collision = HelixBodyCollision::LETHAL_ONLY;
    HelixUtility lethal(lethal_cfg);

    // Exact ball-voxel test: the voxel face is at x = 0.5.
    EXPECT_FALSE(any.viewpointValid(view, nullptr, Eigen::Vector3d(0.25, 0.05, 0.05)));
    EXPECT_TRUE(any.viewpointValid(view, nullptr, Eigen::Vector3d(0.15, 0.05, 0.05)));
    EXPECT_FALSE(any.viewpointValid(view, nullptr, Eigen::Vector3d(0.55, 0.05, 0.05)));
    // A voxel inside the ball's bounding cube but outside the ball: the
    // corner (0.3, 0.3) is 0.354 m from (0.05, 0.05).
    HelixMapView diag(0.1);
    diag.upsert(diag.centerOf(key(3, 3, 0)), makeCell(1, 0.9f, 0.1f, 0.0f, 10));
    diag.finalize();
    EXPECT_TRUE(any.viewpointValid(diag, nullptr, Eigen::Vector3d(0.05, 0.05, 0.05)));
    EXPECT_FALSE(any.viewpointValid(diag, nullptr, Eigen::Vector3d(0.15, 0.15, 0.05)));

    // LETHAL_ONLY ignores a low-cost cell and keeps a lethal one.
    EXPECT_TRUE(lethal.viewpointValid(view, nullptr, Eigen::Vector3d(0.25, 0.05, 0.05)));
    EXPECT_TRUE(lethal.viewpointValid(view, nullptr, Eigen::Vector3d(0.55, 0.05, 0.05)));
    view.upsert(view.centerOf(key(5, 0, 0)), makeCell(0, 0.9f, 0.1f, 0.0f, 95));
    view.finalize();
    EXPECT_FALSE(lethal.viewpointValid(view, nullptr, Eigen::Vector3d(0.25, 0.05, 0.05)));
    EXPECT_TRUE(lethal.viewpointValid(view, nullptr, Eigen::Vector3d(0.15, 0.05, 0.05)));
}

// ===========================================================================
// Small contract items
// ===========================================================================

TEST(HelixUtility, TaskRelevanceIsClamped) {
    HelixUtilityConfig cfg;
    cfg.task_relevance = {5.0, -3.0, std::numeric_limits<double>::quiet_NaN(), 0.25};

    // Both the constructor and setConfig clamp phi to [0,1].
    HelixUtility util(cfg);
    HelixUtility util2;
    util2.setConfig(cfg);
    for (const HelixUtility* u : {&util, &util2}) {
        ASSERT_EQ(u->config().task_relevance.size(), 4u);
        EXPECT_EQ(u->config().task_relevance[0], 1.0);
        EXPECT_EQ(u->config().task_relevance[1], 0.0);
        EXPECT_EQ(u->config().task_relevance[2], 0.0);
        EXPECT_EQ(u->config().task_relevance[3], 0.25);
    }

    // A fully uncertain class-0 wall: u_res = 1, phi = 1 after clamping.
    HelixMapView view(0.1);
    buildWall(view, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, 0.0f, 1.0f, 0.0f, 50));
    view.finalize();
    EXPECT_NEAR(util.taskRelevance(util.castRays(view, poseAt(0, 0, 0))), 1.0, 1e-12);

    // TR itself is clamped even for out-of-range cell fields.
    HelixMapView odd(0.1);
    buildWall(odd, 1.0, -1.5, 1.5, -1.0, 1.0, makeCell(0, -1.0f, 2.0f, 0.0f, 50));
    odd.finalize();
    const double tr = util.taskRelevance(util.castRays(odd, poseAt(0, 0, 0)));
    EXPECT_LE(tr, 1.0);
    EXPECT_GE(tr, 0.0);
}

TEST(HelixMapView, EntropyFieldAndSortedOutputs) {
    // New field: default 1 (maximum entropy), carried through the view.
    EXPECT_FLOAT_EQ(HelixCell().entropy, 1.0f);
    HelixMapView one(0.1);
    HelixCell c = makeCell(2, 0.7f, 0.3f, 0.0f, 20);
    c.entropy = 0.42f;
    one.upsert(Eigen::Vector3d(0.05, 0.05, 0.05), c);
    ASSERT_NE(one.at(key(0, 0, 0)), nullptr);
    EXPECT_FLOAT_EQ(one.at(key(0, 0, 0))->entropy, 0.42f);

    // The same cells inserted in two different orders give identical
    // outputs: lists sorted by key, and a bit-identical vacuity sum.
    std::vector<std::pair<HelixMapView::Key, HelixCell>> cells;
    for (int ix = -6; ix <= 6; ++ix) {
        for (int iy = -6; iy <= 6; ++iy) {
            const float vacuity = 0.05f + 0.07f * static_cast<float>((ix * 7 + iy * 13 + 200) % 13);
            cells.emplace_back(key(ix, iy, 0), makeCell(1, 0.9f, vacuity, 0.0f, 10));
        }
    }
    HelixMapView forward(0.1), backward(0.1);
    for (size_t i = 0; i < cells.size(); ++i) {
        forward.upsert(forward.centerOf(cells[i].first), cells[i].second);
        const auto& r = cells[cells.size() - 1 - i];
        backward.upsert(backward.centerOf(r.first), r.second);
    }
    forward.finalize();
    backward.finalize();
    EXPECT_EQ(forward.totalVacuity(), backward.totalVacuity());

    const auto ff = forward.frontierCells(50);
    const auto fb = backward.frontierCells(50);
    const auto hf = forward.highVacuityCells(0.5);
    const auto hb = backward.highVacuityCells(0.5);
    ASSERT_EQ(ff.size(), 169u);  // a lone slab: the legacy rule flags every cell
    ASSERT_EQ(ff.size(), fb.size());
    ASSERT_EQ(hf.size(), hb.size());
    ASSERT_GT(hf.size(), 0u);
    for (size_t i = 0; i < ff.size(); ++i) {
        EXPECT_TRUE(ff[i] == fb[i]);
        if (i > 0) {
            EXPECT_TRUE(forward.keyOf(ff[i - 1]) < forward.keyOf(ff[i]));
        }
    }
    for (size_t i = 0; i < hf.size(); ++i) {
        EXPECT_TRUE(hf[i] == hb[i]);
        if (i > 0) {
            EXPECT_TRUE(forward.keyOf(hf[i - 1]) < forward.keyOf(hf[i]));
        }
    }
}

// ===========================================================================
// Repeat discount and unknown rays in IG
// ===========================================================================

namespace {

/// Hand-made ray statistics: `hits` cells plus unknown, blocked and free rays.
HelixUtility::RayStats makeRays(const std::vector<HelixCell>& hits, int num_unknown,
                                int num_blocked = 0, int num_free = 0) {
    HelixUtility::RayStats rays;
    for (size_t i = 0; i < hits.size(); ++i) {
        HelixUtility::RayHit hit;
        hit.key = key(static_cast<int>(i), 0, 0);
        hit.cell = hits[i];
        rays.hits.push_back(hit);
    }
    rays.num_unknown = num_unknown;
    rays.num_blocked = num_blocked;
    rays.num_free = num_free;
    rays.num_rays = static_cast<int>(hits.size()) + num_unknown + num_blocked + num_free;
    return rays;
}

HelixCell seenCell(int cls, float confidence, float vacuity, int num_obs) {
    HelixCell c = makeCell(cls, confidence, vacuity, 0.0f, 100);
    c.num_obs = static_cast<uint16_t>(num_obs);
    return c;
}

}  // namespace

TEST(HelixRepeatDiscount, RhoIsDecayToThePowerOfTheFrameCount) {
    EXPECT_EQ(HelixCell().num_obs, 0);  // not counted: no discount
    EXPECT_DOUBLE_EQ(HelixUtilityConfig().repeat_decay, 0.7);
    EXPECT_TRUE(HelixUtilityConfig().ig_counts_unknown);

    EXPECT_EQ(helixRepeatDiscount(0.7, 0), 1.0);
    EXPECT_DOUBLE_EQ(helixRepeatDiscount(0.7, 1), 0.7);
    EXPECT_DOUBLE_EQ(helixRepeatDiscount(0.7, 3), 0.7 * 0.7 * 0.7);
    EXPECT_DOUBLE_EQ(helixRepeatDiscount(0.5, 10), 1.0 / 1024.0);
    // Off, and everything outside (0, 1): exactly 1.
    for (double off : {1.0, 1.5, 0.0, -0.3, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        EXPECT_EQ(helixRepeatDiscount(off, 7), 1.0) << off;
    }
    // Saturated count: tiny, finite, never negative.
    const double tiny = helixRepeatDiscount(0.7, 65535);
    EXPECT_GE(tiny, 0.0);
    EXPECT_LT(tiny, 1e-300);

    // The utility stores an unusable decay as 1 and keeps a usable one.
    HelixUtilityConfig cfg;
    cfg.repeat_decay = 0.4;
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).config().repeat_decay, 0.4);
    for (double bad : {0.0, -1.0, 1.2, std::numeric_limits<double>::quiet_NaN()}) {
        cfg.repeat_decay = bad;
        EXPECT_EQ(HelixUtility(cfg).config().repeat_decay, 1.0) << bad;
        HelixUtility util;
        util.setConfig(cfg);
        EXPECT_EQ(util.config().repeat_decay, 1.0) << bad;
    }
    cfg.repeat_decay = 0.5;
    const HelixUtility util(cfg);
    EXPECT_DOUBLE_EQ(util.repeatDiscount(seenCell(0, 0.5f, 0.5f, 2)), 0.25);
    EXPECT_EQ(util.repeatDiscount(seenCell(0, 0.5f, 0.5f, 0)), 1.0);
}

TEST(HelixRepeatDiscount, GainTermsByHand) {
    // A map whose class histogram is known: 6 cells of class 0, 2 of class 1.
    HelixMapView view(0.1);
    for (int i = 0; i < 6; ++i) {
        view.upsert(view.centerOf(key(i, 0, 0)), makeCell(0, 0.5f, 0.5f, 0.0f, 100));
    }
    for (int i = 0; i < 2; ++i) {
        view.upsert(view.centerOf(key(i, 5, 0)), makeCell(1, 0.5f, 0.5f, 0.0f, 100));
    }
    view.finalize();
    ASSERT_DOUBLE_EQ(view.classFrequency(0), 0.75);
    ASSERT_DOUBLE_EQ(view.classFrequency(1), 0.25);

    // Three hits (seen 0, 1 and 3 times), one unclassified hit seen twice,
    // 2 unknown rays, 1 blocked and 1 free ray: N = 8.
    const std::vector<HelixCell> hits = {
        seenCell(0, 0.75f, 0.5f, 0),
        seenCell(1, 0.5f, 0.25f, 1),
        seenCell(0, 0.25f, 0.75f, 3),
        seenCell(-1, 0.0f, 1.0f, 2),
    };
    const HelixUtility::RayStats rays = makeRays(hits, 2, 1, 1);
    ASSERT_EQ(rays.num_rays, 8);

    HelixUtilityConfig cfg;
    cfg.repeat_decay = 0.5;
    cfg.task_relevance = {0.2, 0.8};  // unclassified: the default 0.5
    const double rho[4] = {1.0, 0.5, 0.125, 0.25};

    // IG = (sum kappa rho + N_unknown) / N.
    const double hit_mass = 0.5 * rho[0] + 0.25 * rho[1] + 0.75 * rho[2] + 1.0 * rho[3];
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).informationGain(rays), (hit_mass + 2.0) / 8.0);
    // SN = (N_unknown + sum rho (1 - f_c)) / N; an unclassified hit has novelty 1.
    const double novelty = rho[0] * 0.25 + rho[1] * 0.75 + rho[2] * 0.25 + rho[3] * 1.0;
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).semanticNovelty(rays, view), (2.0 + novelty) / 8.0);
    // TR = mean over hits of phi_c * 0.5 (kappa + 1 - confidence) * rho.
    const double residual[4] = {0.5 * (0.5 + 0.25), 0.5 * (0.25 + 0.5), 0.5 * (0.75 + 0.75),
                                0.5 * (1.0 + 1.0)};
    const double phi[4] = {0.2, 0.8, 0.2, 0.5};
    double relevance = 0.0;
    for (int i = 0; i < 4; ++i) {
        relevance += phi[i] * residual[i] * rho[i];
    }
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).taskRelevance(rays), relevance / 4.0);

    // Without the unknown rays in IG: hits only.
    cfg.ig_counts_unknown = false;
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).informationGain(rays), hit_mass / 8.0);
    // SN always counts the unknown rays.
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).semanticNovelty(rays, view), (2.0 + novelty) / 8.0);

    // UR does not depend on the observation count.
    HelixUtilityConfig plain = cfg;
    plain.repeat_decay = 1.0;
    EXPECT_EQ(HelixUtility(cfg).uncertaintyReduction(rays, view),
              HelixUtility(plain).uncertaintyReduction(rays, view));

    // A surface seen more often is worth less, monotonically, in all three.
    double last_ig = 2.0, last_sn = 2.0, last_tr = 2.0;
    cfg.ig_counts_unknown = true;
    const HelixUtility util(cfg);
    for (int n : {0, 1, 2, 5, 20}) {
        const HelixUtility::RayStats repeated =
            makeRays(std::vector<HelixCell>(6, seenCell(1, 0.5f, 0.5f, n)), 0);
        const double ig = util.informationGain(repeated);
        const double sn = util.semanticNovelty(repeated, view);
        const double tr = util.taskRelevance(repeated);
        EXPECT_LT(ig, last_ig);
        EXPECT_LT(sn, last_sn);
        EXPECT_LT(tr, last_tr);
        EXPECT_DOUBLE_EQ(ig, 0.5 * std::pow(0.5, n));
        last_ig = ig;
        last_sn = sn;
        last_tr = tr;
    }
    // Every ray unknown: IG and SN are both 1, whatever the decay.
    const HelixUtility::RayStats unknown = makeRays({}, 16);
    EXPECT_DOUBLE_EQ(util.informationGain(unknown), 1.0);
    EXPECT_DOUBLE_EQ(util.semanticNovelty(unknown, view), 1.0);
    EXPECT_DOUBLE_EQ(util.taskRelevance(unknown), 0.0);
}

// repeat_decay = 1 and ig_counts_unknown = false are the gains as they were
// before the discount: plain sums that never read num_obs.
TEST(HelixRepeatDiscount, DecayOneIsTheOldBehaviourBitForBit) {
    HelixMapView view(0.1), counted(0.1);
    // A wall with varied cells; `counted` holds the same cells with counts.
    int i = 0;
    const HelixMapView::Key lo = view.keyOf(Eigen::Vector3d(1.0, -1.5, -1.0));
    const HelixMapView::Key hi = view.keyOf(Eigen::Vector3d(1.0, 1.5, 1.0));
    for (int iy = lo.y; iy <= hi.y; ++iy) {
        for (int iz = lo.z; iz <= hi.z; ++iz, ++i) {
            HelixCell cell = makeCell(i % 5 == 0 ? -1 : i % 3, 0.2f + 0.07f * (i % 11),
                                      0.05f + 0.09f * (i % 10), 0.0f, 100);
            view.upsert(view.centerOf(key(lo.x, iy, iz)), cell);
            cell.num_obs = static_cast<uint16_t>(1 + i % 9);
            counted.upsert(counted.centerOf(key(lo.x, iy, iz)), cell);
        }
    }
    view.finalize();
    counted.finalize();

    HelixUtilityConfig old;
    old.repeat_decay = 1.0;
    old.ig_counts_unknown = false;
    old.task_relevance = {0.2, 0.7, 0.5};
    const HelixUtility util(old);
    const Eigen::Isometry3d vp = poseAt(0.0, 0.0, 0.0, 0.5);
    const Eigen::Isometry3d robot = poseAt(-0.4, 0.1, 0.0);
    const HelixUtility::RayStats rays = util.castRays(view, vp);
    ASSERT_GT(rays.hits.size(), 50u);
    ASSERT_GT(rays.num_unknown, 0);  // the wall does not fill the frustum

    // The old formulas, written out.
    double vacuity_sum = 0.0;
    double novelty_sum = static_cast<double>(rays.num_unknown);
    double relevance_sum = 0.0;
    for (const auto& hit : rays.hits) {
        vacuity_sum += static_cast<double>(hit.cell.vacuity);
        const int cls = static_cast<int>(hit.cell.pred_class);
        novelty_sum += cls < 0 ? 1.0 : 1.0 - view.classFrequency(cls);
        const double residual = 0.5 * (static_cast<double>(hit.cell.vacuity) +
                                       (1.0 - static_cast<double>(hit.cell.confidence)));
        const double phi = (cls >= 0 && cls < 3) ? old.task_relevance[cls] : 0.5;
        relevance_sum += phi * residual;
    }
    EXPECT_EQ(util.informationGain(rays), vacuity_sum / rays.num_rays);
    EXPECT_EQ(util.semanticNovelty(rays, view),
              std::min(std::max(novelty_sum / rays.num_rays, 0.0), 1.0));
    EXPECT_EQ(util.taskRelevance(rays),
              std::min(std::max(relevance_sum / rays.hits.size(), 0.0), 1.0));

    // The observation counts change nothing with decay 1 ...
    const HelixTerms a = util.evaluate(view, vp, robot);
    const HelixTerms b = util.evaluate(counted, vp, robot);
    EXPECT_EQ(a.ig, b.ig);
    EXPECT_EQ(a.sn, b.sn);
    EXPECT_EQ(a.tr, b.tr);
    EXPECT_EQ(a.ur, b.ur);
    EXPECT_EQ(a.total, b.total);
    // ... and lower IG, SN, TR and the total with the default decay.
    HelixUtilityConfig discounted = old;
    discounted.repeat_decay = 0.7;
    const HelixTerms c = HelixUtility(discounted).evaluate(counted, vp, robot);
    EXPECT_LT(c.ig, a.ig);
    EXPECT_LT(c.sn, a.sn);
    EXPECT_LT(c.tr, a.tr);
    EXPECT_EQ(c.ur, a.ur);
    EXPECT_LT(c.total, a.total);
    // A view without counts (num_obs = 0) is not discounted at all.
    const HelixTerms d = HelixUtility(discounted).evaluate(view, vp, robot);
    EXPECT_EQ(d.ig, a.ig);
    EXPECT_EQ(d.sn, a.sn);
    EXPECT_EQ(d.tr, a.tr);
}

// Unknown space must outrank a surface that was already seen: the unknown
// ray counts in IG and SN, the seen hit is discounted in IG, SN and TR.
TEST(HelixRepeatDiscount, UnknownSpaceOutranksASeenSurface) {
    // Towards +X a wall seen 6 times with the typical map vacuity, towards
    // -X nothing at all (legacy semantics: every ray there is unknown).
    HelixMapView view(0.1);
    HelixCell wall = makeCell(0, 0.6f, 0.37f, 0.0f, 100);
    wall.num_obs = 6;
    buildWall(view, 1.0, -2.5, 2.5, -2.0, 2.0, wall);
    view.finalize();
    const Eigen::Isometry3d robot = poseAt(0.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d at_wall = poseAt(0.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d at_unknown = poseAt(0.0, 0.0, 0.0, M_PI);

    HelixUtilityConfig old;
    old.repeat_decay = 1.0;
    old.ig_counts_unknown = false;
    const HelixUtility before(old);
    const HelixUtility after{HelixUtilityConfig()};
    ASSERT_EQ(before.castRays(view, at_wall).num_unknown, 0);
    ASSERT_TRUE(before.castRays(view, at_unknown).hits.empty());

    // Gains only (MC differs by the half turn, which is the point of cause 1).
    const auto gain = [](const HelixTerms& t, const HelixWeights& w) {
        return w.w_ig * t.ig + w.w_sn * t.sn + w.w_tr * t.tr;
    };
    const HelixWeights w;
    const HelixTerms wall_old = before.evaluate(view, at_wall, robot);
    const HelixTerms unknown_old = before.evaluate(view, at_unknown, robot);
    const HelixTerms wall_new = after.evaluate(view, at_wall, robot);
    const HelixTerms unknown_new = after.evaluate(view, at_unknown, robot);
    // Before: the unknown view has IG 0 and SN 1, the seen wall IG + SN + TR.
    EXPECT_DOUBLE_EQ(unknown_old.ig, 0.0);
    EXPECT_DOUBLE_EQ(unknown_old.sn, 1.0);
    EXPECT_NEAR(wall_old.ig, 0.37, 1e-6);
    // After: the unknown view has IG 1 and SN 1; the wall is discounted by 0.7^6.
    EXPECT_DOUBLE_EQ(unknown_new.ig, 1.0);
    EXPECT_DOUBLE_EQ(unknown_new.sn, 1.0);
    const double rho = std::pow(0.7, 6);
    EXPECT_NEAR(wall_new.ig, 0.37 * rho, 1e-6);
    EXPECT_NEAR(wall_new.sn, wall_old.sn * rho, 1e-9);
    EXPECT_NEAR(wall_new.tr, wall_old.tr * rho, 1e-9);
    EXPECT_GT(gain(unknown_new, w), gain(wall_new, w) + 1.0);
    // The margin of the unknown view over the wall grew by the whole IG weight.
    EXPECT_GT(gain(unknown_new, w) - gain(wall_new, w),
              gain(unknown_old, w) - gain(wall_old, w) + 1.0);

    // With a free-space layer a ray is unknown only where it enters space
    // that was never carved: here every ray leaves the carved ball.
    HelixOccupancy occ;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -3; k <= 3; ++k) {
                const Eigen::Vector3d c((i + 0.5) * 0.1, (j + 0.5) * 0.1, (k + 0.5) * 0.1);
                occ.integrateRay(c, c, false);  // one free voxel
            }
        }
    }
    const HelixUtility::RayStats rays = after.castRays(view, at_unknown, &occ);
    EXPECT_TRUE(rays.hits.empty());
    EXPECT_EQ(rays.num_unknown, rays.num_rays);
    EXPECT_DOUBLE_EQ(after.informationGain(rays), 1.0);
    EXPECT_DOUBLE_EQ(before.informationGain(rays), 0.0);
}

// =============================================================================
// HelixFrameCounter: the num_obs input of the live mapper
// =============================================================================

namespace {

MapConfig counterMapConfig() {
    MapConfig cfg;
    cfg.resolution = 0.05;
    cfg.num_classes = 5;
    cfg.origin_x = -1.0;
    cfg.origin_y = -1.0;
    cfg.origin_z = -0.5;
    cfg.size_x = 2.0;
    cfg.size_y = 2.0;
    cfg.size_z = 1.0;
    return cfg;
}

/// One frame of primitives: @p copies identical primitives at @p centre, so
/// every cell they reach gets @p copies kernel updates in this frame.
std::vector<GaussianPrimitive> framePrimitives(const Vector3d& centre, int copies,
                                               int cls, double timestamp) {
    std::vector<GaussianPrimitive> prims;
    for (int i = 0; i < copies; ++i) {
        GaussianPrimitive g(static_cast<uint32_t>(i), centre, cls);
        g.covariance = Matrix3d::Identity() * 0.004;
        g.class_probabilities.assign(5, 0.05);
        g.class_probabilities[static_cast<size_t>(cls)] = 0.8;
        g.uncertainty = 0.2;
        g.conflict = 0.1;
        g.point_count = 20;
        g.total_weight = 1.0;
        g.length_scale = 0.15;
        g.reachability = 0.7;
        g.timestamp = timestamp;
        prims.push_back(g);
    }
    return prims;
}

/// Exact float position of a cell view, the independent key of the tests.
std::tuple<float, float, float> exactPosition(const SemanticMap::CellView& v) {
    return std::make_tuple(v.x, v.y, v.z);
}

}  // namespace

TEST(HelixFrameCounter, CountsFramesNotKernelUpdates) {
    const MapConfig cfg = counterMapConfig();
    SemanticMap map(cfg);
    AdaptiveKernel kernel{KernelConfig()};
    HelixFrameCounter counter(map.getConfig());

    // Frames 1 and 2: two overlapping primitives (two kernel updates per cell
    // and frame). Frame 3: one primitive elsewhere.
    const std::vector<std::vector<GaussianPrimitive>> frames = {
        framePrimitives(Vector3d(0.0, 0.0, 0.0), 2, 1, 1.0),
        framePrimitives(Vector3d(0.0, 0.0, 0.0), 2, 1, 2.0),
        framePrimitives(Vector3d(0.6, 0.0, 0.0), 1, 2, 3.0),
    };
    std::map<std::tuple<float, float, float>, int> expected;  // independent count
    for (const auto& prims : frames) {
        map.update(prims, kernel);
        const std::vector<SemanticMap::CellView> touched = map.popDirtyViews();
        ASSERT_FALSE(touched.empty());
        for (const auto& v : touched) {
            ++expected[exactPosition(v)];
        }
        counter.addFrame(touched);
        EXPECT_TRUE(map.popDirtyViews().empty()) << "popDirtyViews() clears the set";
    }

    const std::vector<SemanticMap::CellView> views = map.getCellViews();
    ASSERT_EQ(views.size(), expected.size());
    EXPECT_EQ(counter.size(), expected.size());
    int seen_twice = 0;
    int seen_once = 0;
    for (const auto& v : views) {
        const auto it = expected.find(exactPosition(v));
        ASSERT_NE(it, expected.end());
        EXPECT_EQ(counter.frames(v), it->second);
        seen_twice += it->second == 2 ? 1 : 0;
        seen_once += it->second == 1 ? 1 : 0;
    }
    EXPECT_GT(seen_twice, 0) << "cells of frames 1 and 2";
    EXPECT_GT(seen_once, 0) << "cells of frame 3 only";

    // The mapper's own counter counts kernel updates: 2 per frame near the
    // overlapping primitives, so it is larger than the frame count there.
    bool kernel_updates_exceed_frames = false;
    for (const MapCell& cell : map.getOccupiedCells()) {
        SemanticMap::CellView v;
        v.x = static_cast<float>(cell.position.x());
        v.y = static_cast<float>(cell.position.y());
        v.z = static_cast<float>(cell.position.z());
        EXPECT_GE(cell.state.observation_count, counter.frames(v));
        kernel_updates_exceed_frames |= cell.state.observation_count > counter.frames(v);
    }
    EXPECT_TRUE(kernel_updates_exceed_frames);

    // The vector form gives the same counts, in order.
    const std::vector<uint16_t> bulk = counter.frames(views);
    ASSERT_EQ(bulk.size(), views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        EXPECT_EQ(bulk[i], counter.frames(views[i]));
    }
}

TEST(HelixFrameCounter, PoppingTheDirtySetDoesNotChangeTheMap) {
    const MapConfig cfg = counterMapConfig();
    SemanticMap counted(cfg);
    SemanticMap plain(cfg);
    AdaptiveKernel kernel{KernelConfig()};
    HelixFrameCounter counter(counted.getConfig());

    for (int f = 0; f < 4; ++f) {
        const Vector3d centre(0.1 * f, -0.05 * f, 0.02 * f);
        const auto prims = framePrimitives(centre, 1 + f % 2, 1 + f % 3, 10.0 + f);
        counted.update(prims, kernel);
        counter.addFrame(counted.popDirtyViews());
        plain.update(prims, kernel);  // its dirty set is never read
    }

    auto byIndex = [](std::vector<MapCell> cells) {
        std::sort(cells.begin(), cells.end(), [](const MapCell& a, const MapCell& b) {
            return std::make_tuple(a.ix, a.iy, a.iz) < std::make_tuple(b.ix, b.iy, b.iz);
        });
        return cells;
    };
    const std::vector<MapCell> a = byIndex(counted.getOccupiedCells());
    const std::vector<MapCell> b = byIndex(plain.getOccupiedCells());
    ASSERT_EQ(a.size(), b.size());
    ASSERT_GT(a.size(), 10u);
    for (size_t i = 0; i < a.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(std::make_tuple(a[i].ix, a[i].iy, a[i].iz),
                  std::make_tuple(b[i].ix, b[i].iy, b[i].iz));
        ASSERT_EQ(a[i].state.log_odds.size(), b[i].state.log_odds.size());
        for (int c = 0; c < a[i].state.log_odds.size(); ++c) {
            EXPECT_EQ(a[i].state.log_odds(c), b[i].state.log_odds(c));
        }
        EXPECT_EQ(a[i].state.observation_count, b[i].state.observation_count);
        EXPECT_EQ(a[i].state.last_update_time, b[i].state.last_update_time);
        EXPECT_EQ(a[i].nav_cost, b[i].nav_cost);
        EXPECT_EQ(a[i].vacuity, b[i].vacuity);
        EXPECT_EQ(a[i].conflict, b[i].conflict);
        EXPECT_EQ(a[i].vacuity_acc, b[i].vacuity_acc);
        EXPECT_EQ(a[i].conflict_acc, b[i].conflict_acc);
        EXPECT_EQ(a[i].weight_acc, b[i].weight_acc);
        EXPECT_EQ(a[i].functional.traversable, b[i].functional.traversable);
        EXPECT_EQ(a[i].functional.obstacle, b[i].functional.obstacle);
        EXPECT_EQ(a[i].functional.confidence, b[i].functional.confidence);
    }
}

TEST(HelixFrameCounter, SaturatesAt65535AndClears) {
    MapConfig cfg = counterMapConfig();
    HelixFrameCounter counter(cfg);
    SemanticMap::CellView v{};
    const Vector3d centre = cfg.indexToPosition(7, 8, 9);
    v.x = static_cast<float>(centre.x());
    v.y = static_cast<float>(centre.y());
    v.z = static_cast<float>(centre.z());
    SemanticMap::CellView other = v;
    other.x += static_cast<float>(cfg.resolution);

    EXPECT_EQ(counter.frames(v), 0u) << "never counted";
    const std::vector<SemanticMap::CellView> frame = {v};
    for (int i = 0; i < 65540; ++i) {
        counter.addFrame(frame);
    }
    EXPECT_EQ(counter.frames(v), 65535u);
    EXPECT_EQ(counter.frames(other), 0u) << "the neighbour is a different cell";
    EXPECT_EQ(counter.size(), 1u);

    counter.clear();
    EXPECT_EQ(counter.size(), 0u);
    EXPECT_EQ(counter.frames(v), 0u);
}

TEST(HelixFrameCounter, KeysFollowTheMapLatticeNotTheOriginZeroGrid) {
    // Origin half a voxel off the origin-0 grid: every cell centre lies on a
    // boundary of that grid, so floor(centre / resolution) is ambiguous. The
    // counter keys by the map's own lattice index and keeps neighbours apart.
    MapConfig cfg = counterMapConfig();
    cfg.origin_x = -1.025;
    cfg.origin_y = -1.025;
    cfg.origin_z = -0.525;
    HelixFrameCounter counter(cfg);
    std::vector<SemanticMap::CellView> row;
    for (int i = 0; i < 40; ++i) {
        const Vector3d c = cfg.indexToPosition(i, 3, 4);
        SemanticMap::CellView v{};
        v.x = static_cast<float>(c.x());
        v.y = static_cast<float>(c.y());
        v.z = static_cast<float>(c.z());
        row.push_back(v);
    }
    for (int i = 0; i < 40; ++i) {
        // Cell i is counted in frames i..39: 40 - i frames.
        counter.addFrame(std::vector<SemanticMap::CellView>(row.begin(), row.begin() + i + 1));
    }
    EXPECT_EQ(counter.size(), 40u);
    for (int i = 0; i < 40; ++i) {
        EXPECT_EQ(counter.frames(row[static_cast<size_t>(i)]), 40 - i) << "cell " << i;
    }
}

// =============================================================================
// Time-budget extensions: view bins, view-aware discount, frames along the
// move, unknown-space memory, motion time
// =============================================================================

TEST(HelixTimeBudget, ViewBinSectorAndBandByHand) {
    const Eigen::Vector3d s(0.0, 0.0, 1.0);
    // Looking along +x: sector 4 of 8; the range picks the band.
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(0.5, 0.0, 1.0)), 4);
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(1.5, 0.0, 1.0)), 8 + 4);
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(3.0, 0.0, 1.0)), 16 + 4);
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(0.0, 0.5, 1.0)), 6);    // +y
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(0.0, -0.5, 1.0)), 2);   // -y
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(-0.5, 0.0, 1.0)), 7);   // -x, the seam
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(-0.5, -1e-6, 1.0)), 0);
    // Every bin is in range, and opposite sides never share one.
    for (int k = 0; k < 64; ++k) {
        const double a = -M_PI + (k + 0.5) * (2.0 * M_PI / 64.0);
        for (double r : {0.5, 1.5, 3.0}) {
            const Eigen::Vector3d p = s + r * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0);
            const Eigen::Vector3d q = s - r * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0);
            const int bin = helixViewBin(s, p);
            EXPECT_GE(bin, 0);
            EXPECT_LT(bin, kHelixNumViewBins);
            EXPECT_NE(bin, helixViewBin(s, q));
        }
    }
    EXPECT_EQ(helixViewBin(s, Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0, 0)), 0);
    EXPECT_EQ(helixViewCount(0u), 0);
    EXPECT_EQ(helixViewCount(0xBu), 3);
    EXPECT_EQ(helixViewCount(0xFFFFFFu), kHelixNumViewBins);
}

TEST(HelixTimeBudget, HitWeightOfASeenSideAndOfANewSide) {
    HelixUtilityConfig cfg;
    cfg.repeat_decay = 0.5;
    cfg.view_aware = true;
    cfg.view_decay = 0.8;
    const HelixUtility util(cfg);
    HelixUtility::RayHit hit;
    hit.cell = seenCell(1, 0.9f, 0.6f, 3);
    hit.view_bin = 5;
    EXPECT_DOUBLE_EQ(util.hitWeight(hit), 0.125);          // no view mask: gamma_o^3
    hit.cell.view_mask = (1u << 5) | (1u << 9);
    EXPECT_DOUBLE_EQ(util.hitWeight(hit), 0.125);          // seen from bin 5 before
    hit.view_bin = 6;
    EXPECT_NEAR(util.hitWeight(hit), 0.8 * 0.8, 1e-12);    // a new side; two bins saw it
    hit.cell.view_mask = (1u << 5);
    EXPECT_NEAR(util.hitWeight(hit), 0.8, 1e-12);

    cfg.view_aware = false;                                // off: the repeat discount
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).hitWeight(hit), 0.125);
    cfg.view_aware = true;
    cfg.view_decay = 7.0;                                  // outside (0, 1]: stored as 1
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).config().view_decay, 1.0);
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).hitWeight(hit), 1.0);
    // The defaults leave every extension off.
    EXPECT_FALSE(HelixUtilityConfig().view_aware);
    EXPECT_DOUBLE_EQ(HelixUtilityConfig().path_frame_spacing, 0.0);
}

TEST(HelixTimeBudget, PathFramesAndMotionTime) {
    HelixUtilityConfig cfg;
    cfg.path_frame_spacing = 0.5;
    cfg.clock_overhead = 2.0;
    cfg.clock_speed = 2.0;
    cfg.clock_yaw_rate = 1.0;
    const HelixUtility util(cfg);
    const Eigen::Isometry3d robot = poseAt(0.0, 0.0, 1.0, 0.0);
    const Eigen::Isometry3d goal = poseAt(1.2, 0.0, 1.0, M_PI / 2.0);
    const auto frames = util.pathFrames(robot, goal);
    ASSERT_EQ(frames.size(), 3u);  // at 0.5 m, at 1.0 m, and the viewpoint
    const auto yaw = [](const Eigen::Isometry3d& p) {
        const Eigen::Vector3d h = p.rotation() * Eigen::Vector3d::UnitX();
        return std::atan2(h.y(), h.x());
    };
    EXPECT_NEAR(frames[0].translation().x(), 0.5, 1e-12);
    EXPECT_NEAR(frames[1].translation().x(), 1.0, 1e-12);
    EXPECT_NEAR(yaw(frames[0]), (0.5 / 1.2) * M_PI / 2.0, 1e-12);
    EXPECT_NEAR(yaw(frames[1]), (1.0 / 1.2) * M_PI / 2.0, 1e-12);
    EXPECT_TRUE(frames[2].isApprox(goal));
    // A frame exactly at the end is the viewpoint itself, not a second frame.
    EXPECT_EQ(util.pathFrames(robot, poseAt(1.0, 0.0, 1.0)).size(), 2u);
    EXPECT_EQ(util.pathFrames(robot, poseAt(0.4, 0.0, 1.0)).size(), 1u);
    // The turn goes the short way.
    const auto back = util.pathFrames(poseAt(0, 0, 1, 3.0), poseAt(1.0, 0, 1, -3.0));
    ASSERT_EQ(back.size(), 2u);
    EXPECT_NEAR(std::fabs(yaw(back[0])), M_PI, 1e-9);  // half way from 3.0 to -3.0 through pi

    EXPECT_NEAR(util.motionTime(goal, robot), 2.0 + 1.2 / 2.0 + (M_PI / 2.0) / 1.0, 1e-12);
    cfg.path_frame_spacing = 0.0;
    EXPECT_EQ(HelixUtility(cfg).pathFrames(robot, goal).size(), 1u);

    // Fixed rate in time: T = 2 + 0.6 + pi/2 = 4.17 s, a frame every second,
    // position and yaw moving evenly; a turn on the spot has frames too.
    cfg.path_frame_period = 1.0;
    cfg.path_frame_spacing = 0.5;  // ignored when the period is set
    const HelixUtility timed(cfg);
    const double duration = timed.motionTime(goal, robot);
    const auto ticks = timed.pathFrames(robot, goal);
    ASSERT_EQ(ticks.size(), 5u);  // at 1, 2, 3, 4 s and the viewpoint
    for (int k = 1; k <= 4; ++k) {
        EXPECT_NEAR(ticks[k - 1].translation().x(), 1.2 * k / duration, 1e-12);
        EXPECT_NEAR(yaw(ticks[k - 1]), (M_PI / 2.0) * k / duration, 1e-12);
    }
    const auto spin = timed.pathFrames(robot, poseAt(0.0, 0.0, 1.0, M_PI / 2.0));
    ASSERT_EQ(spin.size(), 4u);   // T = 2 + pi/2 = 3.57 s: 1, 2, 3 s and the viewpoint
    EXPECT_NEAR(yaw(spin[0]), (M_PI / 2.0) / (2.0 + M_PI / 2.0), 1e-12);
    EXPECT_NEAR(spin[0].translation().x(), 0.0, 1e-12);
    cfg.path_frame_period = 0.0;
    cfg.path_frame_spacing = 0.0;
    cfg.clock_speed = 0.0;     // a part without a rate is left out
    cfg.clock_yaw_rate = 0.0;
    EXPECT_DOUBLE_EQ(HelixUtility(cfg).motionTime(goal, robot), 2.0);
}

TEST(HelixTimeBudget, FramesOfAMoveCountACubeOnce) {
    HelixUtilityConfig cfg;
    cfg.repeat_decay = 1.0;
    cfg.union_cell = 0.2;
    const HelixUtility util(cfg);
    HelixMapView map(0.1);
    map.finalize();
    const auto hit = [](int x, int y, int z, float vacuity) {
        HelixUtility::RayHit h;
        h.key = key(x, y, z);
        h.cell = seenCell(1, 0.9f, vacuity, 0);
        return h;
    };
    HelixUtility::RayStats a, b;
    a.num_rays = b.num_rays = 4;
    a.hits = {hit(0, 0, 0, 0.5f), hit(5, 0, 0, 0.3f)};
    b.hits = {hit(1, 1, 1, 0.9f)};                    // the cube of (0, 0, 0): the best counts
    a.num_unknown = 2;
    a.unknown_keys = {key(10, 0, 0), key(11, 0, 0)};  // one cube
    b.num_unknown = 1;
    b.unknown_keys = {key(20, 0, 0)};
    double unknown_part = -1.0;
    std::vector<Eigen::Vector3d> points;
    const double ig = util.informationGain({a, b}, map, nullptr, &unknown_part, &points);
    EXPECT_NEAR(ig, (0.9f + 0.3f + 2.0) / 4.0, 1e-6);
    EXPECT_DOUBLE_EQ(unknown_part, 0.5);
    ASSERT_EQ(points.size(), 2u);
    EXPECT_NEAR(points[0].x(), 1.1, 1e-12);
    EXPECT_NEAR(points[1].x(), 2.1, 1e-12);

    // One earlier look into the first region halves its weight.
    HelixUnknownMemory memory(0.4, 0.5);
    EXPECT_TRUE(memory.enabled());
    memory.note({points[0], points[0]});
    EXPECT_EQ(memory.looks(points[0]), 1);
    EXPECT_EQ(memory.looks(points[1]), 0);
    EXPECT_DOUBLE_EQ(memory.weight(points[0]), 0.5);
    const double ig2 = util.informationGain({a, b}, map, &memory, &unknown_part);
    EXPECT_NEAR(ig2, (0.9f + 0.3f + 0.5 + 1.0) / 4.0, 1e-6);
    EXPECT_DOUBLE_EQ(unknown_part, 1.5 / 4.0);
    // One frame, per ray: both rays of the first region count 0.5.
    EXPECT_NEAR(util.informationGain(a, map, &memory, &unknown_part),
                (0.5f + 0.3f + 0.5 + 0.5) / 4.0, 1e-6);
    EXPECT_DOUBLE_EQ(unknown_part, 0.25);
    // Decay 1 is off: nothing is remembered, every weight is 1.
    HelixUnknownMemory off(0.4, 1.0);
    off.note({points[0]});
    EXPECT_FALSE(off.enabled());
    EXPECT_EQ(off.size(), 0u);
    EXPECT_DOUBLE_EQ(off.weight(points[0]), 1.0);
    EXPECT_DOUBLE_EQ(util.informationGain(a, map, &off), util.informationGain(a));
}

// ===========================================================================
// Search-and-rescue prior
// ===========================================================================

namespace {
HelixSearchPrior::Config priorConfig(double beta_low, double beta_hide) {
    HelixSearchPrior::Config c;
    c.beta_low = beta_low;
    c.beta_hide = beta_hide;
    c.z_low = 0.6;
    c.radius = 0.5;
    c.cell = 0.1;
    c.min_confidence = 0.5;
    c.classes = {6, 13};  // table, desk
    return c;
}
}  // namespace

TEST(HelixSearchPrior, LowSpaceAndSpaceNearFurnitureWeighMore) {
    HelixMapView view(0.1);
    const Eigen::Vector3d table(1.05, 1.05, 0.75);
    view.upsert(table, makeCell(6, 0.9f, 0.1f, 0.0f, 0));
    view.upsert(Eigen::Vector3d(3.05, 3.05, 1.05), makeCell(0, 0.9f, 0.1f, 0.0f, 100));  // a wall
    view.upsert(Eigen::Vector3d(5.05, 1.05, 0.75), makeCell(13, 0.3f, 0.1f, 0.0f, 0));   // unsure desk
    view.finalize();
    HelixSearchPrior prior;
    prior.configure(priorConfig(2.0, 3.0));
    ASSERT_TRUE(prior.enabled());
    ASSERT_TRUE(prior.usesMap());
    const std::vector<HelixSearchPrior::Cell> changed = prior.build(view);
    // One furniture cell grown by 0.5 m on a 0.1 m grid: the 81 cells within 5 cells.
    EXPECT_EQ(prior.numHideCells(), 81u);
    EXPECT_EQ(changed.size(), 81u);
    EXPECT_TRUE(std::is_sorted(changed.begin(), changed.end()));
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(1.05, 1.05, 0.1)), 6.0);   // low, under the table
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(1.45, 1.05, 0.1)), 6.0);   // 0.4 m away
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(1.75, 1.05, 0.1)), 3.0);   // 0.7 m away: low only
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(1.05, 1.05, 0.9)), 1.0);   // above z_low
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(3.05, 3.05, 0.1)), 3.0);   // near a wall only
    EXPECT_DOUBLE_EQ(prior.weight(Eigen::Vector3d(5.05, 1.05, 0.1)), 3.0);   // the unsure desk does not count
    // The same map again changes nothing; the table turned into a wall clears it all.
    EXPECT_TRUE(prior.build(view).empty());
    view.upsert(table, makeCell(0, 0.9f, 0.1f, 0.0f, 100));
    view.finalize();
    EXPECT_EQ(prior.build(view).size(), 81u);
    EXPECT_EQ(prior.numHideCells(), 0u);
    // Off: weight 1 everywhere, and no map is read.
    HelixSearchPrior off;
    off.configure(priorConfig(0.0, 0.0));
    EXPECT_FALSE(off.enabled());
    EXPECT_TRUE(off.build(view).empty());
    EXPECT_DOUBLE_EQ(off.weight(Eigen::Vector3d(1.05, 1.05, 0.1)), 1.0);
}

TEST(HelixSearchPrior, InformationGainWeighsEachUnknownRay) {
    HelixMapView view(0.1);
    view.upsert(Eigen::Vector3d(1.05, 1.05, 0.75), makeCell(6, 0.9f, 0.1f, 0.0f, 0));
    view.finalize();
    HelixSearchPrior prior;
    prior.configure(priorConfig(2.0, 3.0));
    prior.build(view);
    HelixUtility util{HelixUtilityConfig()};
    HelixUtility::RayStats rays;
    rays.num_rays = 4;
    rays.num_unknown = 2;
    rays.unknown_keys = {view.keyOf(Eigen::Vector3d(1.05, 1.05, 0.15)),   // low, near the table: 6
                         view.keyOf(Eigen::Vector3d(3.05, 3.05, 1.05))};  // high: 1
    double unknown = -1.0;
    EXPECT_DOUBLE_EQ(util.informationGain(rays, view, nullptr, &unknown, &prior), 7.0 / 4.0);
    EXPECT_DOUBLE_EQ(unknown, 7.0 / 4.0);
    // Without the prior every unknown ray counts 1.
    EXPECT_DOUBLE_EQ(util.informationGain(rays, view, nullptr, &unknown, nullptr), 2.0 / 4.0);
    // Over frames, a cube counts once with the weight at its centre.
    std::vector<HelixUtility::RayStats> frames{rays, rays};
    EXPECT_DOUBLE_EQ(util.informationGain(frames, view, nullptr, &unknown, nullptr, &prior), 7.0 / 4.0);
}

// =============================================================================
// Free mask (HelixFreeMask): speed only
// =============================================================================

TEST(HelixFreeMask, GivesWhatTheLookUpsGiveBitForBit) {
    // (map resolution, free-space resolution, bit valid for any point of the voxel)
    struct Grid { double fine, coarse; bool points; };
    for (const Grid& g : {Grid{0.05, 0.1, true}, Grid{0.1, 0.1, true}, Grid{0.05, 0.2, true},
                          Grid{0.05, 0.12, false}, Grid{0.1, 0.05, false}}) {
        SCOPED_TRACE("resolutions " + std::to_string(g.fine) + " " + std::to_string(g.coarse));
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> unit(0.0, 1.0), u(-2.0, 2.0), uz(-0.3, 2.2);
        HelixOccupancyConfig occ_config;
        occ_config.resolution = g.coarse;
        HelixOccupancy occ(occ_config);
        HelixMapView view(g.fine);
        HelixFreeMask mask;
        EXPECT_FALSE(mask.build(view, occ));  // nothing known
        EXPECT_TRUE(mask.empty());
        for (int i = 0; i < 500; ++i) {
            const Eigen::Vector3d a(u(rng), u(rng), uz(rng)), b(u(rng), u(rng), uz(rng));
            const bool hit = unit(rng) < 0.7;
            occ.integrateRay(a, b, hit);
            if (hit || unit(rng) < 0.3) {  // also cells in known-free space
                HelixCell c = makeCell(i % 12, 0.6f, static_cast<float>(unit(rng)), 0.1f,
                                       unit(rng) < 0.5 ? 100 : (unit(rng) < 0.5 ? 20 : -1));
                view.upsert(b, c);
            }
        }
        view.finalize();
        ASSERT_TRUE(mask.build(view, occ));
        EXPECT_EQ(mask.holdsForPoints(), g.points);

        // Every voxel, also outside the box of the known ones.
        const HelixMapView::Key lo = view.keyOf(Eigen::Vector3d(-2.5, -2.5, -0.8));
        const HelixMapView::Key hi = view.keyOf(Eigen::Vector3d(2.5, 2.5, 2.7));
        size_t free = 0, wrong = 0;
        for (int x = lo.x; x <= hi.x; ++x) {
            for (int y = lo.y; y <= hi.y; ++y) {
                for (int z = lo.z; z <= hi.z; ++z) {
                    const HelixMapView::Key k = key(x, y, z);
                    const bool expected = view.at(k) == nullptr &&
                                          occ.state(view.centerOf(k)) == HelixOccState::FREE;
                    wrong += mask.free(k) != expected;
                    free += expected;
                }
            }
        }
        EXPECT_EQ(wrong, 0u);
        EXPECT_GT(free, 1000u);
        EXPECT_FALSE(mask.free(key(std::numeric_limits<int>::max(), 0, 0)));
        EXPECT_FALSE(mask.free(key(std::numeric_limits<int>::min(), 0, 0)));

        HelixUtilityConfig config;
        config.sensor.num_rays = 200;
        config.sensor.mount_pitch_down = 0.35;
        config.body_collision = HelixBodyCollision::LETHAL_ONLY;
        config.robot_radius = 0.15;
        const HelixUtility util(config);
        size_t hits = 0, unknown = 0, valid = 0;
        for (int i = 0; i < 120; ++i) {
            Eigen::Vector3d p(u(rng), u(rng), 1.2);
            if (i % 2 == 0) {  // on voxel borders and centres, where rounding decides
                p = Eigen::Vector3d(std::round(p.x() / g.fine) * g.fine,
                                    std::round(p.y() / g.fine) * g.fine, 1.2);
            }
            const Eigen::Isometry3d pose = poseAt(p.x(), p.y(), p.z(), 3.1 * u(rng));
            const auto a = util.castRays(view, pose, &occ);
            const auto b = util.castRays(view, pose, &occ, &mask);
            ASSERT_EQ(a.hits.size(), b.hits.size());
            for (size_t j = 0; j < a.hits.size(); ++j) {
                EXPECT_TRUE(a.hits[j].key == b.hits[j].key);
                EXPECT_EQ(a.hits[j].view_bin, b.hits[j].view_bin);
                EXPECT_EQ(a.hits[j].cell.vacuity, b.hits[j].cell.vacuity);
            }
            EXPECT_TRUE(a.unknown_keys == b.unknown_keys);
            EXPECT_EQ(a.num_unknown, b.num_unknown);
            EXPECT_EQ(a.num_blocked, b.num_blocked);
            EXPECT_EQ(a.num_free, b.num_free);
            hits += a.hits.size();
            unknown += a.unknown_keys.size();

            const Eigen::Vector3d q(u(rng), u(rng), 1.0);
            EXPECT_EQ(util.pointRisk(view, p, &occ), util.pointRisk(view, p, &occ, &mask));
            EXPECT_EQ(util.clearanceRisk(view, p, &occ), util.clearanceRisk(view, p, &occ, &mask));
            EXPECT_EQ(util.approachRisk(view, p, q, &occ), util.approachRisk(view, p, q, &occ, &mask));
            EXPECT_EQ(util.collisionRisk(view, p, q, &occ),
                      util.collisionRisk(view, p, q, &occ, &mask));
            EXPECT_EQ(util.costmap3D(view, p, &occ), util.costmap3D(view, p, &occ, &mask));
            const bool ok = util.viewpointValid(view, &occ, p);
            EXPECT_EQ(ok, util.viewpointValid(view, &occ, p, &mask));
            valid += ok;
            HelixEvalOptions with, without;
            with.free_mask = &mask;
            const HelixTerms ta = util.evaluate(view, pose, poseAt(q.x(), q.y(), 1.2), &occ, without);
            const HelixTerms tb = util.evaluate(view, pose, poseAt(q.x(), q.y(), 1.2), &occ, with);
            EXPECT_EQ(ta.total, tb.total);
            EXPECT_EQ(ta.risk, tb.risk);
        }
        EXPECT_GT(hits, 0u);
        EXPECT_GT(unknown, 0u);
        EXPECT_GT(valid, 0u);

        // Too large a box: no mask, and nothing else changes.
        EXPECT_FALSE(mask.build(view, occ, 10));
        EXPECT_TRUE(mask.empty());
        EXPECT_FALSE(mask.free(key(0, 0, 10)));
        const auto a = util.castRays(view, poseAt(0, 0, 1.2), &occ);
        const auto b = util.castRays(view, poseAt(0, 0, 1.2), &occ, &mask);
        EXPECT_EQ(a.hits.size(), b.hits.size());
        EXPECT_TRUE(a.unknown_keys == b.unknown_keys);
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
