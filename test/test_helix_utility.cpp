/**
 * @file test_helix_utility.cpp
 * @brief Unit tests for the HELIX seven-term viewpoint utility: the sparse
 *        evidential map view (HelixMapView) and every utility term of
 *        HelixUtility, evaluated on synthetic walls and blocks.
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/helix_utility.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <set>
#include <tuple>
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

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
