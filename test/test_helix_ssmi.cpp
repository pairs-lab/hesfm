/**
 * @file test_helix_ssmi.cpp
 * @brief Unit tests of the SSMI baseline (ssmi_policy.h): the closed form of
 *        Prop. 3 against the term-by-term Eq. 13, f >= 0, reference values,
 *        the ordering of the paper's Fig. 3, the released kernel, the map to
 *        log-odds mapping, the released footprint radii (metric on every
 *        frontier grid), Eq. 12 across the frames of a move, the class slots
 *        of hit voxels only, the end of the mission and the determinism of a
 *        planning step.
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
#include <cstdlib>
#include <map>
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

TEST(HelixSsmiKernel, CellsNearerThanRangeMinBlockButAreNeverHit) {
    // RayInformation::pass() for the first runs = Eq. 13 without the hit
    // events of those cells (the camera returns nothing there).
    std::mt19937_64 rng(11);
    std::uniform_int_distribution<int> width(1, 6);
    std::uniform_real_distribution<double> logodds(-kClampLogOdds, kClampLogOdds);
    double worst = 0.0;
    for (int trial = 0; trial < 500; ++trial) {
        std::vector<ssmi::Run> near;
        std::vector<ssmi::Run> far;
        for (int r = 0; r < 2; ++r) {
            std::vector<double> a = {0.0};
            std::vector<double> b = {0.0};
            for (int k = 0; k < kSlots; ++k) {
                a.push_back(logodds(rng) - 4.0);  // mostly free, as near the robot
                b.push_back(logodds(rng));
            }
            near.emplace_back(width(rng), a);
            far.emplace_back(width(rng), b);
        }
        RayInformation ray;
        int blind = 0;
        for (const ssmi::Run& r : near) {
            ray.pass(cellTerms(r.second.data(), kSlots, kInc), r.first);
            blind += r.first;
        }
        for (const ssmi::Run& r : far) {
            ray.add(cellTerms(r.second.data(), kSlots, kInc), r.first);
        }
        std::vector<ssmi::Run> all = near;
        all.insert(all.end(), far.begin(), far.end());
        const double brute = rayInformationCells(expand(all), kSlots, kInc, Kernel::PAPER, blind);
        worst = std::max(worst, relativeDifference(ray.value(), brute));
        // Fewer hit events than the ray from the sensor, more blocking than none.
        EXPECT_LE(ray.value(), rayInformationSrle(all, kSlots, kInc) + 1e-15);
    }
    EXPECT_LE(worst, 1e-12);
    // An occupied cell at the clamp in front of the camera blocks the ray.
    const std::vector<double> wall = {0.0, 9.21, 9.21, 9.21, 9.21};
    RayInformation blocked;
    blocked.pass(cellTerms(wall.data(), kSlots, kInc), 2);
    blocked.add(cellTerms(unknownVector().data(), kSlots, kInc), 20);
    EXPECT_LT(blocked.value(), 1e-7);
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
// Released footprint
// =============================================================================

TEST(HelixSsmiFootprint, MaskRadiusOfTheReleasedFootprint) {
    // footprints.py on the tricky_circle hull (checked with numpy): the
    // pixels of the hull rotated by -pi are {0, 1}^2 at 0.5 m, so the radius
    // is ceil(sqrt 2) + 1 = 3 cells.
    EXPECT_EQ(releasedMaskRadius(0.5), 3);
    EXPECT_EQ(releasedMaskRadius(0.1), 5);
    EXPECT_EQ(releasedMaskRadius(0.2), 4);
    EXPECT_EQ(releasedMaskRadius(0.25), 3);
    EXPECT_EQ(releasedMaskRadius(0.05), 8);
    EXPECT_EQ(releasedMaskRadius(1.0), 3);
    // delta of oriented_astar on the released 0.5 m map, in metres.
    EXPECT_DOUBLE_EQ(releasedGoalTolerance(), 1.5);
    // draw_circumscribed: mask radius + 1 = 4 cells = 2.0 m at 0.5 m, kept
    // at 2.0 m on any frontier grid.
    EXPECT_DOUBLE_EQ(releasedRobotDisc(), 2.0);
    EXPECT_EQ(releasedRobotDiscCells(0.5), 4);
    EXPECT_EQ(releasedRobotDiscCells(0.1), 20);
    EXPECT_EQ(releasedRobotDiscCells(0.2), 10);
    EXPECT_EQ(releasedRobotDiscCells(0.3), 7);  // 2.1 m, the nearest whole cells
}

TEST(HelixSsmiFootprint, ToleranceAndRobotDiscAreMetricOnEveryFrontierGrid) {
    // The released planner's map is 0.5 m; a finer frontier grid must keep
    // its metric delta (1.5 m) and robot disc (2.0 m), not its cell counts.
    SimConfig sim = defaultSimConfig();
    sim.frame_period_s = 1.0;
    hesfm::HelixOccupancy occupancy;
    const Eigen::Vector3d origin(0.0, 0.0, 1.2);
    std::vector<Eigen::Vector3d> free_dirs;
    for (int a = 0; a < 36; ++a) {
        free_dirs.emplace_back(std::cos(a * M_PI / 18.0), std::sin(a * M_PI / 18.0), 0.0);
    }
    occupancy.integrateScan(origin, {}, free_dirs, 3.0);
    PlannerLayers layers;
    layers.occupancy = &occupancy;
    MapSnapshot snapshot{0.05};
    for (const char* res : {"0.5", "0.1", "0.2"}) {
        for (const char* tolerance : {"", "1.0"}) {
            PolicyOptions o;
            o.config = &sim;
            o.params = {{"frontier_res", res}, {"after", "stop"}};
            if (tolerance[0] != '\0') {
                o.params["goal_tolerance"] = tolerance;
            }
            std::unique_ptr<Policy> policy = makePolicy("ssmi", o, nullptr);
            ASSERT_NE(policy, nullptr);
            SimRng rng(1);
            PolicyInput in;
            in.snapshot = &snapshot;
            in.map = &snapshot.view;
            in.pose.z = 1.2;
            in.rng = &rng;
            in.extra = &layers;
            policy->plan(in);
            const SsmiPlanInfo& info = static_cast<const SsmiPolicy&>(*policy).lastInfo();
            EXPECT_DOUBLE_EQ(info.goal_tolerance, tolerance[0] != '\0' ? 1.0 : 1.5) << res;
            EXPECT_NEAR(info.robot_disc_cells * std::atof(res), 2.0, 1e-9) << res;
            EXPECT_EQ(info.path_disc_cells, 6);  // the released rule at the 0.1 m voxel
            const std::string d = policy->describeJson();
            EXPECT_NE(d.find("\"robot_disc\": 2.000"), std::string::npos) << d;
            EXPECT_NE(d.find(tolerance[0] != '\0' ? "\"goal_tolerance\": 1.000"
                                                  : "\"goal_tolerance\": 1.500"),
                      std::string::npos)
                << d;
        }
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

    /// wall_pmf: class PMFs on the wall cells; free_pmf: also on cells along
    /// the free rays (as the HESFM kernel spreads evidence into free space).
    explicit World(double opening, bool wall_pmf = true, bool free_pmf = false) {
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
            if (pass == 0 && free_pmf) {
                for (const Eigen::Vector3d& h : hits) {
                    for (double t = 0.5; t < 0.95; t += 0.1) {
                        const Eigen::Vector3d p = origin + t * (h - origin);
                        MapSnapshot::ClassTop3 top;
                        top.cls[0] = 2;
                        top.cls[1] = 4;
                        top.cls[2] = 6;
                        top.p[0] = 0.9f;
                        top.p[1] = 0.05f;
                        top.p[2] = 0.03f;
                        snapshot.class_top3[snapshot.view.keyOf(p)] = top;
                    }
                }
            }
            if (pass == 0 && wall_pmf) {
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
    EXPECT_NE(ssmiPolicy(sim, {{"overlap", "keep"}}), nullptr);
    EXPECT_NE(ssmiPolicy(sim, {{"overlap", "remove"}}), nullptr);
    EXPECT_EQ(ssmiPolicy(sim, {{"overlap", "both"}}), nullptr);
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
        EXPECT_DOUBLE_EQ(info.goal_tolerance, 1.5);  // released delta: 3 cells of 0.5 m
        EXPECT_FALSE(info.contour_sizes.empty());
        EXPECT_TRUE(std::is_sorted(info.contour_sizes.rbegin(), info.contour_sizes.rend()));
        EXPECT_GT(ssmi.hitVoxels(), 0u);
        for (const SsmiCandidate& c : ssmi.lastCandidates()) {
            EXPECT_LE((c.goal - c.frontier).norm(), 1.5 + 1e-9);
            EXPECT_GT(c.length, 0.2);
            EXPECT_GT(c.information, 0.0);
            EXPECT_NEAR(c.score, c.information / c.length, 1e-12);
            // The time protocol from t = 10 s: one frame at every tick of the
            // motion, none at the goal (as the executor).
            EXPECT_EQ(c.frames, static_cast<int>(std::floor(c.motion_time + 1e-9)));
            EXPECT_EQ(c.rays_kept + c.rays_dropped, static_cast<long long>(c.frames) * 32 * 24);
        }
        EXPECT_FALSE(policy->finished());
        policy->onCycle(CycleFeedback());
        EXPECT_FALSE(policy->cycleJson().empty());
        EXPECT_NE(policy->cycleJson().find("\"contour_sizes\": ["), std::string::npos);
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
        const SsmiCandidate& c = ssmi.lastCandidates()[i];
        EXPECT_EQ(c.frames, 1);  // the goal frame only
        EXPECT_NEAR(goals[i].score, c.information / 1.1, 1e-12);
        if (i > 0) {
            EXPECT_LE(goals[i - 1].score, goals[i].score);
        }
        // The heading of the last A* step: one of 8 directions, the goal yaw.
        EXPECT_EQ(goals[i].yaw, c.yaw);
        const double octant = c.yaw / (M_PI / 4.0);
        EXPECT_NEAR(octant, std::round(octant), 1e-12);
        ASSERT_GE(c.path.size(), 3u);
        const Eigen::Vector2d step = c.path.back() - c.path[c.path.size() - 2];
        EXPECT_NEAR(std::atan2(step.y(), step.x()), c.yaw, 1e-12);
    }
}

TEST(HelixSsmiPolicy, Eq12RemovesTheRaysOfLaterFramesThatMeetEarlierOnes) {
    const SimConfig sim = timeProtocol();
    const World world(1.2);
    SimRng rng(3);
    const PolicyInput in = world.input(&rng);
    std::unique_ptr<Policy> remove = ssmiPolicy(sim, {{"rays", "32x24"}});
    std::unique_ptr<Policy> keep = ssmiPolicy(sim, {{"rays", "32x24"}, {"overlap", "keep"}});
    auto& r = static_cast<SsmiPolicy&>(*remove);
    auto& k = static_cast<SsmiPolicy&>(*keep);
    r.recordHits(world.occupancy);
    k.recordHits(world.occupancy);
    SsmiFrame a;
    a.x = 0.3;
    a.y = -0.2;
    a.yaw = 0.4;
    SsmiFrame back = a;
    back.yaw = a.yaw + M_PI;  // the opposite view: no voxel in common beyond range_min
    const SsmiMoveInformation one = r.scoreFrames(in, {a});
    ASSERT_GT(one.information, 0.0);
    EXPECT_EQ(one.rays_dropped, 0);
    EXPECT_EQ(one.rays_kept, 32 * 24);
    // The same frame twice: every ray of the second one is removed.
    const SsmiMoveInformation twice = r.scoreFrames(in, {a, a});
    EXPECT_NEAR(twice.information, one.information, 1e-12 * one.information);
    EXPECT_EQ(twice.rays_dropped, 32 * 24);
    const SsmiMoveInformation twice_kept = k.scoreFrames(in, {a, a});
    EXPECT_NEAR(twice_kept.information, 2.0 * one.information, 1e-12 * one.information);
    EXPECT_EQ(twice_kept.rays_dropped, 0);
    // Opposite views do not overlap: removing changes nothing.
    const SsmiMoveInformation opposite = r.scoreFrames(in, {a, back});
    const SsmiMoveInformation opposite_kept = k.scoreFrames(in, {a, back});
    EXPECT_EQ(opposite.rays_dropped, 0);
    EXPECT_NEAR(opposite.information, opposite_kept.information, 1e-12 * opposite_kept.information);
    // A small step: part of the second frame is new, the rest is removed.
    SsmiFrame turned = a;
    turned.yaw = a.yaw + 0.8;
    const SsmiMoveInformation partial = r.scoreFrames(in, {a, turned});
    EXPECT_GT(partial.rays_dropped, 0);
    EXPECT_LT(partial.rays_dropped, 32 * 24);
    EXPECT_GT(partial.information, one.information);
    EXPECT_LT(partial.information, k.scoreFrames(in, {a, turned}).information);
}

TEST(HelixSsmiPolicy, ClassSlotsOnlyForVoxelsThatWereHit) {
    // The kernel's evidence in free voxels (free_pmf) must not change the
    // information: those voxels were never hit, so they stay occupancy-only.
    const SimConfig sim = timeProtocol();
    const World plain(1.2, true, false);
    const World spread(1.2, true, true);
    const World no_class(1.2, false, false);
    const std::map<std::string, std::string> params = {
        {"min_contour", "3"}, {"after", "stop"}, {"rays", "32x24"}};
    std::vector<std::vector<SsmiCandidate>> ranked;
    for (const World* w : {&plain, &spread, &no_class}) {
        std::unique_ptr<Policy> policy = ssmiPolicy(sim, params);
        SimRng rng(99);
        policy->plan(w->input(&rng));
        ranked.push_back(static_cast<const SsmiPolicy&>(*policy).lastCandidates());
    }
    ASSERT_FALSE(ranked[0].empty());
    ASSERT_EQ(ranked[0].size(), ranked[1].size());
    ASSERT_EQ(ranked[0].size(), ranked[2].size());
    bool differs = false;
    for (std::size_t i = 0; i < ranked[0].size(); ++i) {
        EXPECT_EQ(ranked[0][i].information, ranked[1][i].information);
        differs = differs || ranked[0][i].information != ranked[2][i].information;
    }
    // The walls were hit: their class PMF does change the information.
    EXPECT_TRUE(differs);
}

TEST(HelixSsmiPolicy, FramesEndWithTheTimeBudget) {
    const SimConfig sim = timeProtocol();
    const World world(1.2);
    std::unique_ptr<Policy> policy =
        ssmiPolicy(sim, {{"min_contour", "3"}, {"after", "stop"}, {"rays", "32x24"}});
    SimRng rng(99);
    PolicyInput in = world.input(&rng);
    in.remaining_time = 1.5;  // one tick (t = 11 s) before the budget ends
    policy->plan(in);
    const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*policy);
    ASSERT_FALSE(ssmi.lastCandidates().empty());
    for (const SsmiCandidate& c : ssmi.lastCandidates()) {
        EXPECT_EQ(c.frames, 1);
    }
}

TEST(HelixSsmiPolicy, ClosedRoomHasNoFrontierGoalAndEndsTheMission) {
    const SimConfig sim = timeProtocol();
    const World world(0.0);
    std::unique_ptr<Policy> stop = ssmiPolicy(sim, {{"min_contour", "1"}, {"after", "stop"}});
    SimRng rng(5);
    EXPECT_TRUE(stop->plan(world.input(&rng)).empty());
    const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*stop);
    EXPECT_FALSE(ssmi.lastInfo().no_goal_reason.empty());
    EXPECT_NE(ssmi.lastInfo().no_goal_reason, "no_reachable_candidate");
    EXPECT_DOUBLE_EQ(ssmi.lastInfo().goal_tolerance, 1.5);  // set before the early return
    // after=stop and no frontier left: the method ends its mission.
    EXPECT_TRUE(stop->finished());
    stop->onCycle(CycleFeedback());
    EXPECT_NE(stop->cycleJson().find("\"finished\": true"), std::string::npos);
    // after=random: the random walk follows (64 candidates by default).
    std::unique_ptr<Policy> walk = ssmiPolicy(sim, {{"min_contour", "1"}});
    SimRng rng2(5);
    const std::vector<Goal> goals = walk->plan(world.input(&rng2));
    EXPECT_EQ(goals.size(), 64u);
    for (const Goal& g : goals) {
        EXPECT_EQ(g.type, "random");
    }
    EXPECT_FALSE(walk->finished());
}

TEST(HelixSsmiPolicy, UnreachableFrontiersDoNotEndTheMission) {
    // Frontiers are left but a 3 m footprint fits nowhere: no reachable
    // candidate, an empty plan, and the executor's recovery (not finished).
    const SimConfig sim = timeProtocol();
    const World world(1.2);
    std::unique_ptr<Policy> policy =
        ssmiPolicy(sim, {{"min_contour", "3"}, {"after", "stop"}, {"footprint", "3.0"}});
    SimRng rng(5);
    EXPECT_TRUE(policy->plan(world.input(&rng)).empty());
    const SsmiPolicy& ssmi = static_cast<const SsmiPolicy&>(*policy);
    EXPECT_EQ(ssmi.lastInfo().no_goal_reason, "no_reachable_candidate");
    EXPECT_FALSE(policy->finished());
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
