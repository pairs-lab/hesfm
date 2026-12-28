/**
 * @file test_functional.cpp
 * @brief Unit tests for the HESFM functional layer, evidential costmap,
 *        doorway reasoning, and fractional-anisotropy gating.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include <cstdio>
#include <vector>
#include "hesfm/functional.h"
#include "hesfm/semantic_map.h"
#include "hesfm/types.h"

using namespace hesfm;

namespace {
std::vector<double> oneHot(int idx, int n = 37) {
    std::vector<double> p(n, 0.0);
    if (idx >= 0 && idx < n) p[idx] = 1.0;
    return p;
}
}  // namespace

// ===========================================================================
// Functional attributes
// ===========================================================================

TEST(FunctionalLayer, TraversabilityRewardsConfidentFloor) {
    FunctionalLayer fl;  // default: Y_trav = {floor=1, floor_mat=19}
    auto p = oneHot(1);
    EXPECT_NEAR(fl.traversability(p, 0.0, 0.0), 1.0, 1e-9);
    // Vacuity and conflict both down-weight a nominally traversable cell.
    EXPECT_NEAR(fl.traversability(p, 0.5, 0.0), 0.5, 1e-9);
    EXPECT_NEAR(fl.traversability(p, 0.0, 0.5), 0.5, 1e-9);
    EXPECT_GT(fl.traversability(p, 0.0, 0.0), fl.traversability(p, 0.4, 0.0));
}

TEST(FunctionalLayer, ObstacleRiskRisesWithUncertaintyAndConflict) {
    FunctionalLayer fl;  // Y_obs = {wall=0, person=30}
    auto wall = oneHot(0);
    EXPECT_GE(fl.obstacleRisk(wall, 0.0, 0.0), 0.99);  // clamped to 1
    // Even "free" class gains risk from vacuity/conflict.
    auto floor = oneHot(1);
    EXPECT_GT(fl.obstacleRisk(floor, 0.8, 0.0), fl.obstacleRisk(floor, 0.0, 0.0));
    EXPECT_GT(fl.obstacleRisk(floor, 0.0, 0.8), fl.obstacleRisk(floor, 0.0, 0.0));
}

TEST(FunctionalLayer, SupportRequiresHorizontalGeometry) {
    FunctionalLayer fl;  // Y_supp = {table=6, desk=13, counter=11}
    auto table = oneHot(6);
    EXPECT_NEAR(fl.supportSurface(table, 0.0, /*n_z=*/0.99), 1.0, 1e-9);
    EXPECT_NEAR(fl.supportSurface(table, 0.0, /*n_z=*/0.5), 0.0, 1e-9);  // not horizontal
    EXPECT_LT(fl.supportSurface(table, 0.6, 0.99), fl.supportSurface(table, 0.0, 0.99));
}

TEST(FunctionalLayer, DoubtInsideASetOfClassesCostsNothing) {
    FunctionalConfig cfg;
    cfg.environment = Environment::OUTDOOR;
    cfg.traversable_classes = {1, 2};  // dirt, grass
    cfg.obstacle_classes = {0};        // water
    cfg.risk_aversion = 1.0;           // the unknown is a hazard
    const FunctionalLayer fl(cfg);

    // Dirt or grass: the label is a coin toss, but both are drivable.
    const auto ground = fl.computeFromBelief({0.0, 0.45, 0.45}, 0.10);
    EXPECT_NEAR(ground.traversable, 0.90, 1e-12);
    EXPECT_NEAR(ground.obstacle, 0.10, 1e-12);     // only what is unknown may be water
    EXPECT_NEAR(ground.confidence, 0.45, 1e-12);   // of the label
    EXPECT_NEAR(fl.risk(ground, 0.10), 0.10, 1e-12);

    // Grass or water: the same doubt about the label, and now it matters.
    const auto shore = fl.computeFromBelief({0.45, 0.0, 0.45}, 0.10);
    EXPECT_NEAR(fl.risk(shore, 0.10), 0.55, 1e-12);
    EXPECT_NEAR(shore.obstacle, 0.55, 1e-12);

    // An unknown place is a risk by default, and free for a planner that wants to explore.
    const auto unknown = fl.computeFromBelief({0.0, 0.0, 0.0}, 1.0);
    EXPECT_NEAR(fl.risk(unknown, 1.0), 1.0, 1e-12);
    cfg.risk_aversion = 0.0;
    EXPECT_NEAR(FunctionalLayer(cfg).risk(unknown, 1.0), 0.0, 1e-12);
}

// ===========================================================================
// Evidential costmap
// ===========================================================================

TEST(FunctionalLayer, EvidentialCostPenalisesUncertainFloor) {
    FunctionalLayer fl;
    auto floor = oneHot(1);

    // Confident clear floor.
    auto f1 = fl.compute(floor, /*u=*/0.05, /*delta=*/0.0);
    double c1 = fl.evidentialCost(f1, 0.05, 0.0, false);

    // Glass cabinet: looks like floor but high vacuity (specular reflection).
    auto f2 = fl.compute(floor, /*u=*/0.8, /*delta=*/0.0);
    double c2 = fl.evidentialCost(f2, 0.8, 0.0, false);

    EXPECT_GT(c2, c1);
    EXPECT_GE(fl.costToOccupancy(c2), fl.costToOccupancy(c1));
    EXPECT_GE(fl.costToOccupancy(c1), 0);
    EXPECT_LE(fl.costToOccupancy(c2), 100);
}

TEST(FunctionalLayer, ClosedDoorAddsCost) {
    FunctionalLayer fl;
    auto p = oneHot(7);  // door
    auto f = fl.compute(p, 0.1, 0.0);
    EXPECT_GT(fl.evidentialCost(f, 0.1, 0.0, /*door_closed=*/true),
              fl.evidentialCost(f, 0.1, 0.0, /*door_closed=*/false));
}

TEST(FunctionalLayer, ConfidenceIsOneMinusUMinusDelta) {
    EXPECT_NEAR(FunctionalLayer::confidence(0.2, 0.1), 0.7, 1e-12);
    EXPECT_NEAR(FunctionalLayer::confidence(0.9, 0.5), 0.0, 1e-12);  // clamped
}

// ===========================================================================
// Doorway reasoning
// ===========================================================================

TEST(DoorwayReasoner, DoorStateClassification) {
    DoorwayReasoner dr;
    Plane wall{Vector3d(1, 0, 0), 1.0};
    Plane coplanar{Vector3d(1, 0, 0), 1.0};
    Plane angled{Vector3d(0.7, 0.7, 0).normalized(), 1.0};
    Plane offset{Vector3d(1, 0, 0), 1.4};

    EXPECT_EQ(dr.estimateDoorState(coplanar, wall, 0.1), DoorState::CLOSED);
    EXPECT_EQ(dr.estimateDoorState(angled,   wall, 0.1), DoorState::OPEN);
    EXPECT_EQ(dr.estimateDoorState(offset,   wall, 0.1), DoorState::OPEN);
    EXPECT_EQ(dr.estimateDoorState(coplanar, wall, 0.9), DoorState::UNKNOWN);
    // A flipped normal still describes the same (closed) plane.
    Plane flipped{Vector3d(-1, 0, 0), -1.0};
    EXPECT_EQ(dr.estimateDoorState(flipped, wall, 0.1), DoorState::CLOSED);

    // tau_d must exceed the wall reveal: a closed leaf hangs inside the wall
    // rather than flush with it, so a 0.15 m offset is still CLOSED.  This
    // case fails under the former tau_d = 0.05 m, which no real closed door
    // could satisfy (see config.h and scripts/benchmark/multiscan_door_eval.py).
    Plane recessed{Vector3d(1, 0, 0), 1.15};
    EXPECT_EQ(dr.estimateDoorState(recessed, wall, 0.1), DoorState::CLOSED);
}

TEST(DoorwayReasoner, WallTraversalCrossingPoint) {
    DoorwayReasoner dr;
    Plane wall{Vector3d(1, 0, 0), 0.0};  // x = 0
    Vector3d crossing;
    EXPECT_TRUE(dr.detectWallTraversal(wall, Vector3d(-1, 0.5, 0),
                                       Vector3d(1, 0.5, 0), crossing));
    EXPECT_NEAR(crossing.x(), 0.0, 1e-9);
    EXPECT_NEAR(crossing.y(), 0.5, 1e-9);
    // Same side -> no crossing.
    EXPECT_FALSE(dr.detectWallTraversal(wall, Vector3d(0.5, 0, 0),
                                        Vector3d(1.5, 0, 0), crossing));
}

TEST(DoorwayReasoner, GeometricOpeningDimensions) {
    DoorwayReasoner dr;
    EXPECT_TRUE(dr.validateGeometricOpening(0.9, 2.0));   // typical doorway
    EXPECT_FALSE(dr.validateGeometricOpening(0.3, 2.0));  // too narrow (window/gap)
    EXPECT_FALSE(dr.validateGeometricOpening(0.9, 1.0));  // too short
}

// ===========================================================================
// Fractional anisotropy and gating
// ===========================================================================

TEST(FractionalAnisotropy, KnownShapes) {
    GaussianPrimitive sphere;
    sphere.covariance = Matrix3d::Identity();
    EXPECT_NEAR(sphere.computeFractionalAnisotropy(), 0.0, 1e-9);

    GaussianPrimitive needle;
    needle.covariance = Matrix3d::Zero();
    needle.covariance(0, 0) = 1.0;  // λ = (1, 0, 0)
    EXPECT_NEAR(needle.computeFractionalAnisotropy(), 1.0, 1e-6);

    GaussianPrimitive disk;
    disk.covariance = Matrix3d::Zero();
    disk.covariance(0, 0) = 1.0;
    disk.covariance(1, 1) = 1.0;  // λ = (1, 1, 0)
    EXPECT_NEAR(disk.computeFractionalAnisotropy(), 1.0 / std::sqrt(2.0), 1e-6);
}

TEST(FractionalAnisotropy, GatingPreservesTraceAndPositiveDefinite) {
    GaussianPrimitive g;
    g.covariance = Matrix3d::Zero();
    g.covariance(0, 0) = 0.9;
    g.covariance(1, 1) = 0.3;
    g.covariance(2, 2) = 0.05;
    double fa = g.computeFractionalAnisotropy();

    Matrix3d gated = g.faGatedCovariance(fa);
    EXPECT_NEAR(gated.trace(), g.covariance.trace(), 1e-9);
    Eigen::SelfAdjointEigenSolver<Matrix3d> es(gated);
    EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);

    // FA=0 -> isotropic (all eigenvalues equal); FA=1 -> unchanged.
    Matrix3d iso = g.faGatedCovariance(0.0);
    Eigen::SelfAdjointEigenSolver<Matrix3d> es_iso(iso);
    EXPECT_NEAR(es_iso.eigenvalues()(0), es_iso.eigenvalues()(2), 1e-9);
    Matrix3d same = g.faGatedCovariance(1.0);
    EXPECT_TRUE(same.isApprox(g.covariance, 1e-9));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
