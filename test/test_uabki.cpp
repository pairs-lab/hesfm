/**
 * @file test_uabki.cpp
 * @brief Unit tests for the uncertainty-aware BKI voxel update
 * @author Anonymous Authors
 * @date 2026
 *
 * This is the true-alpha Dirichlet path (`DirichletVoxel`,
 * `update_voxel_ua_bki`), kept alongside the live map's log-odds
 * representation. It is the only place the paper's closed-form vacuity
 * `u = K/S` is available directly, so it is worth keeping green.
 *
 * Converted from an `assert` + `main()` smoke test to gtest. The old form was
 * worse than useless in the shipped configuration: catkin's Release build
 * defines `NDEBUG`, which compiles every `assert` away, so the binary printed
 * "All C++ tests passed" without checking anything. It was also never
 * registered in CMakeLists.txt, so it was not built at all.
 */

#include <gtest/gtest.h>

#include "hesfm/uncertainty_aware_bki.h"

#include <Eigen/Dense>
#include <vector>

using namespace hesfm;

// ---------------------------------------------------------------------------
// Sparse kernel
// ---------------------------------------------------------------------------

TEST(UABKIKernel, PeaksAtZeroDistance) {
    EXPECT_NEAR(sparse_kernel(0.0, 1.0, 1.0), 1.0, 1e-3);
    EXPECT_NEAR(sparse_kernel(0.0, 0.3, 2.5), 2.5, 1e-3);
}

TEST(UABKIKernel, IsCompactlySupported) {
    // Zero at and beyond the length scale — that compact support is the whole
    // point of the sparse kernel (no contribution from far cells).
    EXPECT_DOUBLE_EQ(sparse_kernel(1.0, 1.0, 1.0), 0.0);
    EXPECT_DOUBLE_EQ(sparse_kernel(2.0, 1.0, 1.0), 0.0);
    EXPECT_DOUBLE_EQ(sparse_kernel(1e3, 1.0, 1.0), 0.0);
}

TEST(UABKIKernel, DecreasesWithDistanceInsideSupport) {
    double prev = sparse_kernel(0.0, 1.0, 1.0);
    for (double d : {0.2, 0.4, 0.6, 0.8}) {
        const double k = sparse_kernel(d, 1.0, 1.0);
        EXPECT_GE(k, 0.0);
        EXPECT_LT(k, prev);
        prev = k;
    }
}

// ---------------------------------------------------------------------------
// Uncertainty-aware kernel
// ---------------------------------------------------------------------------

TEST(UABKIUncertaintyKernel, RejectsPointsAboveTheThreshold) {
    UABKIParams p;
    p.u_thr = 0.5;
    p.l_base = 1.0;
    EXPECT_DOUBLE_EQ(ua_kernel(0.1, 0.9, p), 0.0);
    EXPECT_DOUBLE_EQ(ua_kernel(0.1, 0.51, p), 0.0);
    EXPECT_GT(ua_kernel(0.1, 0.49, p), 0.0);
}

TEST(UABKIUncertaintyKernel, ConfidentPointsGetMoreWeight) {
    UABKIParams p;
    p.u_thr = 0.5;
    p.l_base = 1.0;
    const double k_low = ua_kernel(0.1, 0.05, p);
    const double k_med = ua_kernel(0.1, 0.30, p);
    EXPECT_GT(k_low, k_med);
    EXPECT_GT(k_med, 0.0);
}

// ---------------------------------------------------------------------------
// Dirichlet voxel: the true-alpha path, where u = K/S is exact
// ---------------------------------------------------------------------------

TEST(DirichletVoxelTest, StartsAtTotalVacuity) {
    DirichletVoxel v;
    v.init(4, 1.0);
    EXPECT_NEAR(v.vacuity(), 1.0, 1e-3);
}

TEST(DirichletVoxelTest, AccumulationMovesArgmaxAndReducesVacuity) {
    DirichletVoxel v;
    v.init(4, 1.0);
    const double u0 = v.vacuity();

    Eigen::VectorXd p_obs(4);
    p_obs << 0.7, 0.1, 0.1, 0.1;
    v.accumulate(0.5 * p_obs);
    v.accumulate(0.5 * p_obs);

    EXPECT_EQ(v.argmax_class(), 0);
    EXPECT_LT(v.vacuity(), u0) << "evidence must reduce vacuity";
    EXPECT_GE(v.vacuity(), 0.0);
    EXPECT_LE(v.vacuity(), 1.0);
}

TEST(DirichletVoxelTest, VacuityFallsMonotonicallyWithEvidence) {
    DirichletVoxel v;
    v.init(4, 1.0);
    Eigen::VectorXd p_obs(4);
    p_obs << 0.7, 0.1, 0.1, 0.1;
    double prev = v.vacuity();
    for (int i = 0; i < 5; ++i) {
        v.accumulate(p_obs);
        const double u = v.vacuity();
        EXPECT_LT(u, prev);
        prev = u;
    }
}

TEST(DirichletVoxelTest, ConfidenceAndVacuityAreBounded) {
    DirichletVoxel v;
    v.init(4, 1.0);
    Eigen::VectorXd p_obs(4);
    p_obs << 0.25, 0.25, 0.25, 0.25;   // maximally ambiguous evidence
    for (int i = 0; i < 10; ++i) v.accumulate(p_obs);
    EXPECT_GE(v.confidence(), 0.0);
    EXPECT_LE(v.confidence(), 1.0);
    EXPECT_GE(v.vacuity(), 0.0);
    EXPECT_LE(v.vacuity(), 1.0);
}

// ---------------------------------------------------------------------------
// Full update path
// ---------------------------------------------------------------------------

TEST(UABKIUpdate, IntegratesSeveralObservations) {
    UABKIParams p;
    p.u_thr = 0.5;
    p.l_base = 1.0;

    Eigen::VectorXd p_obs(4);
    p_obs << 0.7, 0.1, 0.1, 0.1;

    std::vector<EvidentialObservation> obs;
    for (int i = 0; i < 5; ++i) {
        EvidentialObservation o;
        o.position = Eigen::Vector3d(0.05 * i, 0, 0);
        o.probabilities = p_obs;
        o.uncertainty = 0.1 + 0.1 * i;          // 0.1 .. 0.5
        obs.push_back(o);
    }

    DirichletVoxel v;
    update_voxel_ua_bki(v, Eigen::Vector3d::Zero(), obs, p, 4);
    EXPECT_EQ(v.argmax_class(), 0);
    EXPECT_LT(v.vacuity(), 1.0);
    EXPECT_GE(v.confidence(), 0.0);
    EXPECT_LE(v.confidence(), 1.0);
}

TEST(UABKIUpdate, IgnoresObservationsAboveTheUncertaintyThreshold) {
    UABKIParams p;
    p.u_thr = 0.5;
    p.l_base = 1.0;

    Eigen::VectorXd p_obs(4);
    p_obs << 0.7, 0.1, 0.1, 0.1;

    std::vector<EvidentialObservation> obs;
    for (int i = 0; i < 5; ++i) {
        EvidentialObservation o;
        o.position = Eigen::Vector3d(0.05 * i, 0, 0);
        o.probabilities = p_obs;
        o.uncertainty = 0.95;                   // all above u_thr
        obs.push_back(o);
    }

    DirichletVoxel v;
    update_voxel_ua_bki(v, Eigen::Vector3d::Zero(), obs, p, 4);
    EXPECT_NEAR(v.vacuity(), 1.0, 1e-3)
        << "every observation was gated out, so the voxel must stay uninformed";
}

TEST(UABKIUpdate, EmptyObservationListLeavesTheVoxelUninformed) {
    UABKIParams p;
    const std::vector<EvidentialObservation> none;
    DirichletVoxel v;
    update_voxel_ua_bki(v, Eigen::Vector3d::Zero(), none, p, 4);
    EXPECT_NEAR(v.vacuity(), 1.0, 1e-3);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
