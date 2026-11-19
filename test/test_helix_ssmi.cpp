/**
 * @file test_helix_ssmi.cpp
 * @brief Unit tests of the SSMI baseline (ssmi_policy.h): the closed form of
 *        Prop. 3 against the term-by-term Eq. 13, f >= 0, reference values,
 *        the ordering of the paper's Fig. 3, the released kernel, the map to
 *        log-odds mapping and the determinism of a planning step.
 * @author Anonymous Authors
 * @date 2026
 *
 * Reference values: an independent Python re-implementation written from the
 * paper (6 decimals). Asgharivaskasi and Atanasov, IEEE T-RO 2023,
 * arXiv 2112.04063.
 */

#include <gtest/gtest.h>

#include "helix_sim/layers.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/policies.h"
#include "helix_sim/ssmi_policy.h"

#include "hesfm/helix_occupancy.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace helix_sim;
using namespace helix_sim::ssmi;

namespace {

const Increments kInc;  // psi 1.0, phi -0.1

std::vector<double> unknownVector(int slots = kSlots) {
    std::vector<double> v(static_cast<std::size_t>(slots + 1), kUnknownSlot);
    v[0] = 0.0;
    return v;
}

/// Log-odds relative to free from probabilities (free, class 1, ...).
std::vector<double> fromProbabilities(double p_free, const std::vector<double>& classes) {
    std::vector<double> v = {0.0};
    for (double p : classes) {
        v.push_back(std::log(p / p_free));
    }
    return v;
}

std::vector<std::vector<double>> expand(const std::vector<ssmi::Run>& runs) {
    std::vector<std::vector<double>> cells;
    for (const ssmi::Run& r : runs) {
        for (int i = 0; i < r.first; ++i) {
            cells.push_back(r.second);
        }
    }
    return cells;
}

double relativeDifference(double a, double b) {
    return std::fabs(a - b) / std::max(1.0, std::fabs(b));
}

}  // namespace

// =============================================================================
// Kernel
// =============================================================================

TEST(HelixSsmiKernel, ClosedFormMatchesEq13OnRandomRunLengthEncodings) {
    std::mt19937_64 rng(20261120);
    std::uniform_int_distribution<int> num_runs(1, 6);
    std::uniform_int_distribution<int> width(1, 12);
    std::uniform_real_distribution<double> logodds(-kClampLogOdds, kClampLogOdds);
    for (Kernel kernel : {Kernel::PAPER, Kernel::RELEASE}) {
        double worst = 0.0;
        for (int trial = 0; trial < 2000; ++trial) {
            std::vector<ssmi::Run> runs;
            const int n = num_runs(rng);
            for (int r = 0; r < n; ++r) {
                std::vector<double> chi = {0.0};
                for (int k = 0; k < kSlots; ++k) {
                    chi.push_back(logodds(rng));
                }
                runs.emplace_back(width(rng), chi);
            }
            const double closed = rayInformationSrle(runs, kSlots, kInc, kernel);
            const double brute = rayInformationCells(expand(runs), kSlots, kInc, kernel);
            ASSERT_TRUE(std::isfinite(closed));
            worst = std::max(worst, relativeDifference(closed, brute));
        }
        EXPECT_LE(worst, 1e-12) << (kernel == Kernel::PAPER ? "paper" : "release");
    }
}

TEST(HelixSsmiKernel, LimitFormWhenPassProbabilityTendsToOne) {
    // 1 - pi_0 = 4 e^-40 ~ 2e-17: the closed form would divide by ~0.
    for (double slot : {-40.0, -25.0, -18.5}) {
        for (int w : {1, 2, 7, 45, 200}) {
            std::vector<double> chi(kSlots + 1, slot);
            chi[0] = 0.0;
            const std::vector<ssmi::Run> runs = {{w, chi}, {3, unknownVector()}};
            const double closed = rayInformationSrle(runs, kSlots, kInc);
            const double brute = rayInformationCells(expand(runs), kSlots, kInc);
            ASSERT_TRUE(std::isfinite(closed)) << slot << " " << w;
            EXPECT_LE(relativeDifference(closed, brute), 1e-12) << slot << " " << w;
        }
    }
    CellTerms t;
    std::vector<double> chi(kSlots + 1, -40.0);
    chi[0] = 0.0;
    t = cellTerms(chi.data(), kSlots, kInc);
    EXPECT_LT(t.one_minus_pi0, kLimitForm);
    double s0 = 0.0, s1 = 0.0;
    runSums(t, 10, s0, s1);
    EXPECT_NEAR(s0, 10.0, 1e-12);
    EXPECT_NEAR(s1, 45.0, 1e-12);
}

TEST(HelixSsmiKernel, FIsNonNegative) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> inc(-3.0, 3.0);
    std::uniform_real_distribution<double> logodds(-kClampLogOdds, kClampLogOdds);
    double fmin = 1.0;
    for (int trial = 0; trial < 100000; ++trial) {
        double phi[kSlots + 1];
        double h[kSlots + 1];
        phi[0] = 0.0;
        h[0] = 0.0;
        for (int k = 1; k <= kSlots; ++k) {
            phi[k] = inc(rng);
            h[k] = logodds(rng);
        }
        fmin = std::min(fmin, fPaper(phi, h, kSlots + 1));
    }
    EXPECT_GE(fmin, -1e-14);
    // f of the released increments on a never-seen voxel.
    const std::vector<double> u = unknownVector();
    const CellTerms t = cellTerms(u.data(), kSlots, kInc);
    for (int k = 0; k < kSlots; ++k) {
        EXPECT_NEAR(t.f_hit[k], 0.12688, 5e-6);
    }
    EXPECT_NEAR(t.f_free, 0.00088, 5e-6);
    EXPECT_NEAR(t.pi[0], 0.2165, 5e-5);
    EXPECT_NEAR(t.pi[1], 0.1959, 5e-5);
}

TEST(HelixSsmiKernel, GoldenValuesOfUnknownRays) {
    const struct {
        int voxels;
        double nat;
    } golden[] = {{1, 0.099411}, {2, 0.121081}, {3, 0.125804},
                  {9, 0.127121}, {20, 0.127121}, {90, 0.127121}};
    for (const auto& g : golden) {
        const double mi = rayInformationSrle({{g.voxels, unknownVector()}}, kSlots, kInc);
        EXPECT_NEAR(mi, g.nat, 5e-7) << g.voxels << " unknown voxels";
    }
    // A ray through at least 9 unknown voxels: 0.127121 nat.
    for (int n = 9; n <= 45; ++n) {
        EXPECT_NEAR(rayInformationSrle({{n, unknownVector()}}, kSlots, kInc), 0.127121, 5e-7);
    }
}

TEST(HelixSsmiKernel, PaperFig3SemanticUncertaintyRanksAboveCertainty) {
    // Fig. 3: two walls with p_occ = 0.9; red [0.1, .8, .1] is certain of its
    // class, green [0.1, .45, .45] is not. The binary map cannot tell them
    // apart, the multi-class information can.
    const std::vector<double> red = fromProbabilities(0.1, {0.8, 0.1});
    const std::vector<double> green = fromProbabilities(0.1, {0.45, 0.45});
    const double red1 = rayInformationSrle({{1, red}}, 2, kInc);
    const double green1 = rayInformationSrle({{1, green}}, 2, kInc);
    const double red5 = rayInformationSrle({{5, red}}, 2, kInc);
    const double green5 = rayInformationSrle({{5, green}}, 2, kInc);
    EXPECT_GT(green1, red1);
    EXPECT_GT(green5, red5);
    EXPECT_NEAR(red1, 0.052912, 5e-7);
    EXPECT_NEAR(green1, 0.121515, 5e-7);
    EXPECT_NEAR(red5, 0.058843, 5e-7);
    EXPECT_NEAR(green5, 0.135068, 5e-7);
    // Binary map: both walls are [0.1, 0.9].
    const std::vector<double> occ = fromProbabilities(0.1, {0.9});
    const double binary_red = rayInformationSrle({{1, occ}}, 1, kInc);
    const double binary_green = rayInformationSrle({{1, fromProbabilities(0.1, {0.8 + 0.1})}}, 1, kInc);
    EXPECT_DOUBLE_EQ(binary_red, binary_green);
    EXPECT_NEAR(binary_red, 0.023425, 5e-7);
}

TEST(HelixSsmiKernel, ReleaseKernelReproducesTheReleasedCode) {
    const std::vector<double> u = unknownVector();
    double rows[kSlots + 1];
    fRelease(u.data(), kSlots, kInc, rows);
    const double expected[kSlots + 1] = {0.12157, 0.12157, 0.12157, 0.28646, -0.30804};
    for (int j = 0; j <= kSlots; ++j) {
        EXPECT_NEAR(rows[j], expected[j], 5e-6) << "row " << j;
    }
    EXPECT_NEAR(rayInformationSrle({{20, u}}, kSlots, kInc, Kernel::RELEASE), 0.077680, 5e-7);
    // The paper's kernel on the same ray.
    EXPECT_NEAR(rayInformationSrle({{20, u}}, kSlots, kInc, Kernel::PAPER), 0.127121, 5e-7);
    const double sat = std::log(1e-4 / 0.9999);
    const std::vector<double> free_sat = {0.0, sat, sat, sat, sat};
    const std::vector<double> wall = {0.0, 9.21, -9.21, -9.21, -9.21};
    EXPECT_NEAR(rayInformationSrle({{9, free_sat}, {11, u}}, kSlots, kInc, Kernel::RELEASE),
                0.075790, 5e-7);
    EXPECT_NEAR(rayInformationSrle({{9, free_sat}, {11, wall}}, kSlots, kInc, Kernel::RELEASE),
                1.994976, 5e-7);
    EXPECT_NEAR(rayInformationSrle({{9, free_sat}, {11, u}}, kSlots, kInc, Kernel::PAPER),
                0.126681, 5e-7);
    EXPECT_NEAR(rayInformationSrle({{9, free_sat}, {11, wall}}, kSlots, kInc, Kernel::PAPER),
                0.000044, 5e-7);
}

TEST(HelixSsmiKernel, RunsOfEqualVoxelsMergeExactly) {
    // A run of w voxels equals w runs of one voxel (Def. 3 is lossless).
    const std::vector<double> a = fromProbabilities(0.3, {0.4, 0.2, 0.05, 0.05});
    const std::vector<double> b = unknownVector();
    for (int w = 1; w <= 30; ++w) {
        std::vector<ssmi::Run> split;
        for (int i = 0; i < w; ++i) {
            split.emplace_back(1, a);
        }
        split.emplace_back(4, b);
        const double merged = rayInformationSrle({{w, a}, {4, b}}, kSlots, kInc);
        EXPECT_LE(relativeDifference(merged, rayInformationSrle(split, kSlots, kInc)), 1e-12);
    }
}

// =============================================================================
// Map -> log-odds
// =============================================================================

TEST(HelixSsmiMap, OccupancyLogOddsMapOntoTheSsmiClamp) {
    EXPECT_DOUBLE_EQ(scaleOccupancy(-2.0, -2.0, 3.5), -kClampLogOdds);
    EXPECT_DOUBLE_EQ(scaleOccupancy(3.5, -2.0, 3.5), kClampLogOdds);
    EXPECT_DOUBLE_EQ(scaleOccupancy(0.0, -2.0, 3.5), 0.0);
    EXPECT_NEAR(scaleOccupancy(-1.0, -2.0, 3.5), -4.605, 1e-12);
    EXPECT_NEAR(scaleOccupancy(0.85, -2.0, 3.5), 9.21 * 0.85 / 3.5, 1e-12);
    EXPECT_DOUBLE_EQ(scaleOccupancy(-7.0, -2.0, 3.5), -kClampLogOdds);

    double chi[kSlots + 1];
    unknownChi(kSlots, chi);
    EXPECT_EQ(chi[0], 0.0);
    for (int k = 1; k <= kSlots; ++k) {
        EXPECT_EQ(chi[k], -0.1);
    }
    occupancyChi(-kClampLogOdds, kSlots, chi);
    for (int k = 1; k <= kSlots; ++k) {
        EXPECT_NEAR(chi[k], -kClampLogOdds - std::log(4.0), 1e-12);
    }
    // The occupancy of an occupancy-only voxel is 1e-4 at the free clamp.
    const CellTerms t = cellTerms(chi, kSlots, kInc);
    EXPECT_NEAR(t.one_minus_pi0, 1.0 / (1.0 + std::exp(kClampLogOdds)), 1e-12);

    const double pmf[kSlots] = {0.7, 0.2, 0.1, 0.0};
    semanticChi(kClampLogOdds, pmf, kSlots, chi);
    EXPECT_NEAR(chi[1], kClampLogOdds + std::log(0.7), 1e-12);
    EXPECT_NEAR(chi[2], kClampLogOdds + std::log(0.2), 1e-12);
    EXPECT_NEAR(chi[3], kClampLogOdds + std::log(0.1), 1e-12);
    EXPECT_EQ(chi[4], -kClampLogOdds);  // log 0 clamped
    semanticChi(-5.0, pmf, kSlots, chi);
    EXPECT_NEAR(chi[3], -5.0 + std::log(0.1), 1e-12);
}

TEST(HelixSsmiMap, ClassTop3KeepsTheLowerIdOnATie) {
    Eigen::VectorXd p(6);
    p << 0.1, 0.3, 0.05, 0.3, 0.2, 0.05;
    const MapSnapshot::ClassTop3 top = classTop3(p);
    EXPECT_EQ(top.cls[0], 1);
    EXPECT_EQ(top.cls[1], 3);
    EXPECT_EQ(top.cls[2], 4);
    EXPECT_FLOAT_EQ(top.p[0], 0.3f);
    EXPECT_FLOAT_EQ(top.p[2], 0.2f);
    Eigen::VectorXd two(2);
    two << 0.4, 0.6;
    const MapSnapshot::ClassTop3 small = classTop3(two);
    EXPECT_EQ(small.cls[0], 1);
    EXPECT_EQ(small.cls[1], 0);
    EXPECT_EQ(small.cls[2], -1);
}

// =============================================================================
// Policy
// =============================================================================

namespace {

SimConfig timeProtocol() {
    SimConfig c = defaultSimConfig();
    c.frame_period_s = 1.0;
    c.goal_overhead_s = 2.12;
    c.speed_m_s = 2.32;
    c.yaw_rate_rad_s = 2.35;
    c.plan_time_s = 0.0;
    c.z_flight = 1.2;
    return c;
}

/// A room carved from (0, 0, 1.2): walls at 2.95 m, except an opening of
/// `opening` rad around +x and one of half that around -y, where the rays
/// carve free space to 4.5 m.
/// Wall voxels get a class PMF in the snapshot.
struct World {
    hesfm::HelixOccupancy occupancy;
    MapSnapshot snapshot{0.05};
    PlannerLayers layers;

    explicit World(double opening) {
        const Eigen::Vector3d origin(0.0, 0.0, 1.2);
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<Eigen::Vector3d> hits;
            std::vector<Eigen::Vector3d> free_dirs;
            for (int e = -12; e <= 4; ++e) {
                const double el = e * 2.5 * M_PI / 180.0;
                for (int a = 0; a < 720; ++a) {
                    const double az = a * 0.5 * M_PI / 180.0 - M_PI;
                    const Eigen::Vector3d d(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az),
                                            std::sin(el));
                    // Two openings: `opening` around +x, half of it around -y.
                    if (std::fabs(az) < 0.5 * opening ||
                        std::fabs(az + 0.5 * M_PI) < 0.25 * opening) {
                        free_dirs.push_back(d);
                        continue;
                    }
                    // Square room of half side 2.95 m (mid-voxel), floor at z = 0.
                    const double tx = std::fabs(d.x()) > 1e-9 ? 2.95 / std::fabs(d.x()) : 1e9;
                    const double ty = std::fabs(d.y()) > 1e-9 ? 2.95 / std::fabs(d.y()) : 1e9;
                    const double tz = d.z() < -1e-9 ? 1.2 / -d.z() : 1e9;
                    const double t = std::min(std::min(tx, ty), tz);
                    if (t < 4.5) {
                        hits.push_back(origin + t * d);
                    } else {
                        free_dirs.push_back(d);
                    }
                }
            }
            occupancy.integrateScan(origin, hits, free_dirs, 4.5);
            if (pass == 0) {
                for (const Eigen::Vector3d& h : hits) {
                    MapSnapshot::ClassTop3 top;
                    top.cls[0] = 3;
                    top.cls[1] = 5;
                    top.cls[2] = 7;
                    top.p[0] = 0.6f;
                    top.p[1] = 0.3f;
                    top.p[2] = 0.05f;
                    snapshot.class_top3[snapshot.view.keyOf(h)] = top;
                }
            }
        }
        layers.occupancy = &occupancy;
    }

    PolicyInput input(SimRng* rng) const {
        PolicyInput in;
        in.map = &snapshot.view;
        in.snapshot = &snapshot;
        in.pose.x = 0.0;
        in.pose.y = 0.0;
        in.pose.z = 1.2;
        in.pose.yaw = 0.3;
        in.sim_time = 10.0;
        in.step = 3;
        in.rng = rng;
        in.extra = const_cast<PlannerLayers*>(&layers);
        return in;
    }
};

std::unique_ptr<Policy> ssmiPolicy(const SimConfig& sim, std::map<std::string, std::string> params,
                                   std::string* error = nullptr) {
    PolicyOptions o;
    o.config = &sim;
    o.params = std::move(params);
    return makePolicy("ssmi", o, error);
}

}  // namespace

TEST(HelixSsmiPolicy, FactoryChecksItsKeys) {
    const SimConfig sim = timeProtocol();
    std::string error;
    EXPECT_NE(ssmiPolicy(sim, {}), nullptr);
    EXPECT_NE(ssmiPolicy(sim, {{"select", "release"}, {"min_contour", "5"}, {"rays", "32x24"},
                               {"after", "stop"}, {"cost", "length"}}),
              nullptr);
    EXPECT_NE(ssmiPolicy(sim, {{"cost", "time"}, {"frontier_res", "0.3"}}), nullptr);
    EXPECT_NE(ssmiPolicy(sim, {{"goal_tolerance", "0.4"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"goal_tolerance", "-1"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"select", "both"}}, &error), nullptr);
    EXPECT_NE(error.find("ssmi: bad parameter select=both"), std::string::npos);
    EXPECT_EQ(ssmiPolicy(sim, {{"rays", "64"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"min_contour", "0"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"frontier_res", "0.25"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"unknown_key", "1"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"select", "release"}, {"cost", "time"}}), nullptr);
}

TEST(HelixSsmiPolicy, RanksFrontierGoalsBestFirstAndIsDeterministic) {
    const SimConfig sim = timeProtocol();
    const World world(1.2);
    std::vector<std::vector<Goal>> runs;
    for (int r = 0; r < 2; ++r) {
        std::unique_ptr<Policy> policy =
            ssmiPolicy(sim, {{"min_contour", "3"}, {"after", "stop"}, {"rays", "32x24"}});
        ASSERT_NE(policy, nullptr);
        SimRng rng(99);
        const PolicyInput in = world.input(&rng);
        runs.push_back(policy->plan(in));
        const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*policy);
        const SsmiPlanInfo& info = ssmi.lastInfo();
        EXPECT_TRUE(info.no_goal_reason.empty()) << info.no_goal_reason;
        EXPECT_GT(info.frontier_cells, 0);
        EXPECT_GT(info.semantic_voxels, 0u);
        EXPECT_GT(info.frames_scored, 0);
        EXPECT_DOUBLE_EQ(info.goal_tolerance, 1.0);  // released delta: 2 cells of 0.5 m
        for (const SsmiCandidate& c : ssmi.lastCandidates()) {
            EXPECT_LE((c.goal - c.frontier).norm(), 1.0 + 1e-9);
            EXPECT_GT(c.length, 0.2);
            EXPECT_GT(c.information, 0.0);
            EXPECT_NEAR(c.score, c.information / c.length, 1e-12);
            // The time protocol: a frame every second of the motion and the goal.
            EXPECT_GE(c.frames, static_cast<int>(std::floor(c.motion_time)));
        }
        policy->onCycle(CycleFeedback());
        EXPECT_FALSE(policy->cycleJson().empty());
        if (r == 0) {
            std::printf("cycle: %s\n", policy->cycleJson().c_str());
        }
        EXPECT_FALSE(policy->describeJson().empty());
    }
    ASSERT_GE(runs[0].size(), 2u);
    ASSERT_EQ(runs[0].size(), runs[1].size());
    for (std::size_t i = 0; i < runs[0].size(); ++i) {
        EXPECT_EQ(runs[0][i].x, runs[1][i].x);
        EXPECT_EQ(runs[0][i].y, runs[1][i].y);
        EXPECT_EQ(runs[0][i].yaw, runs[1][i].yaw);
        EXPECT_EQ(runs[0][i].score, runs[1][i].score);
        EXPECT_EQ(runs[0][i].type, "frontier");
        if (i > 0) {
            EXPECT_GE(runs[0][i - 1].score, runs[0][i].score);
        }
        // Goals lie in the carved room or its opening.
        EXPECT_LT(std::hypot(runs[0][i].x, runs[0][i].y), 4.6);
    }
}

TEST(HelixSsmiPolicy, ReleaseVariantRanksTheSmallestScoreFirst) {
    const SimConfig sim = timeProtocol();
    const World world(1.2);
    std::unique_ptr<Policy> policy = ssmiPolicy(
        sim, {{"min_contour", "3"}, {"after", "stop"}, {"rays", "32x24"}, {"select", "release"}});
    ASSERT_NE(policy, nullptr);
    SimRng rng(99);
    const std::vector<Goal> goals = policy->plan(world.input(&rng));
    const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*policy);
    ASSERT_GE(goals.size(), 2u);
    for (std::size_t i = 0; i < goals.size(); ++i) {
        EXPECT_EQ(ssmi.lastCandidates()[i].frames, 1);  // the goal frame only
        EXPECT_NEAR(goals[i].score, ssmi.lastCandidates()[i].information / 1.1, 1e-12);
        if (i > 0) {
            EXPECT_LE(goals[i - 1].score, goals[i].score);
        }
    }
}

TEST(HelixSsmiPolicy, ClosedRoomHasNoFrontierGoal) {
    const SimConfig sim = timeProtocol();
    const World world(0.0);
    std::unique_ptr<Policy> stop = ssmiPolicy(sim, {{"min_contour", "1"}, {"after", "stop"}});
    SimRng rng(5);
    EXPECT_TRUE(stop->plan(world.input(&rng)).empty());
    const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*stop);
    EXPECT_FALSE(ssmi.lastInfo().no_goal_reason.empty());
    // after=random: the random walk follows (64 candidates by default).
    std::unique_ptr<Policy> walk = ssmiPolicy(sim, {{"min_contour", "1"}});
    SimRng rng2(5);
    const std::vector<Goal> goals = walk->plan(world.input(&rng2));
    EXPECT_EQ(goals.size(), 64u);
    for (const Goal& g : goals) {
        EXPECT_EQ(g.type, "random");
    }
}

TEST(HelixSsmiPolicy, NoLayersNoGoal) {
    const SimConfig sim = timeProtocol();
    std::unique_ptr<Policy> policy = ssmiPolicy(sim, {{"after", "stop"}});
    PolicyInput in;
    EXPECT_TRUE(policy->plan(in).empty());
    EXPECT_EQ(static_cast<const SsmiPolicy&>(*policy).lastInfo().no_goal_reason, "no_layers");
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
