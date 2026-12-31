/**
 * @file test_helix_planner.cpp
 * @brief Unit tests for the HELIX four-priority goal selection (HelixPlanner)
 *        on synthetic box rooms built from HelixMapView + HelixOccupancy.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/helix_planner.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace hesfm;

namespace {

using Type = HelixGoalType;

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// -----------------------------------------------------------------------------
// Geometry helpers
// -----------------------------------------------------------------------------

HelixVoxelKey key(int x, int y, int z) {
    HelixVoxelKey k;
    k.x = x;
    k.y = y;
    k.z = z;
    return k;
}

/// Pose at (x,y,z) with the boresight (+X axis) yawed by @p yaw about Z.
Eigen::Isometry3d poseAt(double x, double y, double z, double yaw = 0.0) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = Eigen::Vector3d(x, y, z);
    T.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return T;
}

double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d h = pose.linear() * Eigen::Vector3d::UnitX();
    return std::atan2(h.y(), h.x());
}

double horizontalDistance(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::hypot(a.x() - b.x(), a.y() - b.y());
}

/// Cosine between the pose's boresight and the horizontal direction to @p target.
double facingCosine(const Eigen::Isometry3d& pose, const Eigen::Vector3d& target) {
    Eigen::Vector3d to_target = target - pose.translation();
    to_target.z() = 0.0;
    const Eigen::Vector3d heading = pose.linear() * Eigen::Vector3d::UnitX();
    return heading.dot(to_target.normalized());
}

// -----------------------------------------------------------------------------
// Synthetic box room
// -----------------------------------------------------------------------------
//
// Interior [-2, 2] x [-2, 2] x [0, 2.4] m, carved by one depth scan from its
// centre. At 0.1 m: interior voxels ix, iy in [-20, 19], iz in [0, 23]; wall
// layers ix = 20 / -21, iy = 20 / -21, iz = -1 / 24. Optional door in the +X
// wall: iy in [-5, 4], iz in [0, 19]; the scan carves a cone through it.

const Eigen::Vector3d kRoomCentre(0.05, 0.05, 1.25);
const double kRobotZ = 1.25;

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

HelixCell makeCell(int cls, float vacuity, int nav_cost) {
    HelixCell c;
    c.pred_class = static_cast<int8_t>(cls);
    c.confidence = 0.9f;
    c.vacuity = vacuity;
    c.nav_cost = static_cast<int8_t>(nav_cost);
    return c;
}

/// (voxel key, cell) list of the room shell as HESFM would store it:
/// confident walls (class 0, lethal), floor (class 1, free), ceiling.
std::vector<std::pair<HelixVoxelKey, HelixCell>> shellCells(bool with_door) {
    std::vector<std::pair<HelixVoxelKey, HelixCell>> cells;
    const HelixCell wall = makeCell(0, 0.05f, 100);
    const HelixCell floor = makeCell(1, 0.05f, 0);
    const HelixCell ceiling = makeCell(8, 0.05f, 100);
    for (int a = -20; a <= 19; ++a) {
        for (int iz = 0; iz <= 23; ++iz) {
            const bool door = a >= -5 && a <= 4 && iz <= 19;
            if (!(with_door && door)) {
                cells.emplace_back(key(20, a, iz), wall);
            }
            cells.emplace_back(key(-21, a, iz), wall);
            cells.emplace_back(key(a, 20, iz), wall);
            cells.emplace_back(key(a, -21, iz), wall);
        }
        for (int b = -20; b <= 19; ++b) {
            cells.emplace_back(key(a, b, -1), floor);
            cells.emplace_back(key(a, b, 24), ceiling);
        }
    }
    return cells;
}

/// High-vacuity patch on the west wall: 8 x 8 fine cells = 4 coarse cells
/// (coarse keys x = -6, y in {-1, 0}, z in {2, 3} at factor 4).
void addWestPatch(std::vector<std::pair<HelixVoxelKey, HelixCell>>& cells, float vacuity) {
    for (auto& entry : cells) {
        const HelixVoxelKey& k = entry.first;
        if (k.x == -21 && k.y >= -4 && k.y <= 3 && k.z >= 8 && k.z <= 15) {
            entry.second.vacuity = vacuity;
        }
    }
}

void fill(HelixMapView& view, const std::vector<std::pair<HelixVoxelKey, HelixCell>>& cells) {
    for (const auto& entry : cells) {
        view.upsert(view.centerOf(entry.first), entry.second);
    }
    view.finalize();
}

HelixLandmark makeLandmark(uint32_t id, const Eigen::Vector3d& position, double max_var,
                           bool confirmed = true) {
    HelixLandmark lm;
    lm.id = id;
    lm.position = position;
    // The largest variance is on y: a trace or an x-only test would differ.
    lm.position_cov = Eigen::Vector3d(0.6 * max_var, max_var, 0.6 * max_var).asDiagonal();
    lm.confirmed = confirmed;
    lm.num_observations = 5;
    return lm;
}

/// One room with its map view and free-space layer.
struct Scene {
    HelixMapView view{0.1};
    HelixOccupancy occ;
    HelixLandmarkList landmarks;
    Eigen::Isometry3d robot = poseAt(-1.05, 0.05, kRobotZ);

    explicit Scene(bool with_door, bool west_patch = false) {
        carveRoom(occ, with_door);
        auto cells = shellCells(with_door);
        if (west_patch) {
            addWestPatch(cells, 0.9f);
        }
        fill(view, cells);
    }
};

/// Door room exercising all four tiers at once.
Scene fullScene() {
    Scene s(true, true);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.55, 1.0), 0.30));   // P1
    s.landmarks.push_back(makeLandmark(3, Eigen::Vector3d(0.55, -1.05, 1.0), 0.20));  // P2
    return s;
}

/// Config with every goal kept: no top-K trimming, no de-duplication.
HelixPlannerConfig openConfig() {
    HelixPlannerConfig c;
    c.max_goals = 0;
    c.dedup_dist = -1.0;
    return c;
}

// -----------------------------------------------------------------------------
// Candidate helpers
// -----------------------------------------------------------------------------

bool sameTerms(const HelixTerms& a, const HelixTerms& b) {
    return a.ig == b.ig && a.sn == b.sn && a.tr == b.tr && a.ur == b.ur && a.mc == b.mc &&
           a.risk == b.risk && a.c3d == b.c3d && a.total == b.total;
}

/// Bitwise equality of everything a goal carries.
bool sameCandidate(const HelixCandidate& a, const HelixCandidate& b) {
    return a.pose.matrix() == b.pose.matrix() && a.type == b.type &&
           sameTerms(a.terms, b.terms) && a.score == b.score &&
           a.target_landmark_id == b.target_landmark_id &&
           a.target_vacuity == b.target_vacuity && a.target == b.target;
}

bool sameList(const std::vector<HelixCandidate>& a, const std::vector<HelixCandidate>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!sameCandidate(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

std::vector<HelixCandidate> ofType(const std::vector<HelixCandidate>& goals, Type type) {
    std::vector<HelixCandidate> out;
    for (const auto& g : goals) {
        if (g.type == type) {
            out.push_back(g);
        }
    }
    return out;
}

size_t countType(const std::vector<HelixCandidate>& goals, Type type) {
    return ofType(goals, type).size();
}

/// Landmark id -> goal types proposed for it.
std::map<int, std::set<Type>> typesByLandmark(const std::vector<HelixCandidate>& goals) {
    std::map<int, std::set<Type>> out;
    for (const auto& g : goals) {
        if (g.target_landmark_id >= 0) {
            out[g.target_landmark_id].insert(g.type);
        }
    }
    return out;
}

HelixCandidate handMade(double score, Type type, int landmark_id, double x, double y,
                        double yaw) {
    HelixCandidate c;
    c.pose = poseAt(x, y, 1.0, yaw);
    c.type = type;
    c.score = score;
    c.target_landmark_id = landmark_id;
    return c;
}

/// Best score over the surviving ring samples around @p target.
double bestRingScore(const HelixPlanner& planner, const Scene& s, const Eigen::Vector3d& target,
                     double radius, Type type, int* num_valid = nullptr) {
    double best = -kInf;
    int valid = 0;
    for (const auto& pose : HelixPlanner::ringViewpoints(
             target, radius, kRobotZ, planner.config().num_ring_viewpoints)) {
        HelixCandidate c;
        c.pose = pose;
        c.type = type;
        if (planner.scoreCandidate(s.view, &s.occ, s.robot, c)) {
            best = std::max(best, c.score);
            ++valid;
        }
    }
    if (num_valid != nullptr) {
        *num_valid = valid;
    }
    return best;
}

/// The planner as it was before the repeat discount, the no-op filter, the
/// three frontier radii and the target memory.
HelixPlannerConfig legacyConfig() {
    HelixPlannerConfig c = openConfig();
    c.utility.repeat_decay = 1.0;
    c.utility.ig_counts_unknown = false;
    c.min_goal_dist = 0.0;
    c.frontier_standoff_factors = {0.7};
    c.target_max_attempts = 0;
    return c;
}

void expectConsistentStats(const HelixPlanStats& stats, size_t num_goals) {
    int returned = 0;
    for (const auto& t : stats.tiers) {
        EXPECT_EQ(t.generated, t.valid + t.rejected_invalid + t.rejected_risk +
                                   t.rejected_nonfinite + t.rejected_at_robot);
        EXPECT_LE(t.proposed, t.valid);
        EXPECT_LE(t.returned + t.rejected_duplicate, t.proposed);
        returned += t.returned;
    }
    EXPECT_EQ(static_cast<size_t>(returned), num_goals);
}

}  // namespace

// =============================================================================
// Building blocks
// =============================================================================

TEST(HelixPlannerBlocks, ConfigDefaults) {
    const HelixPlannerConfig c;
    EXPECT_EQ(c.max_goals, 10);
    EXPECT_DOUBLE_EQ(c.risk_gate, 0.85);
    EXPECT_TRUE(c.enable_p1 && c.enable_p2 && c.enable_p3 && c.enable_p4);
    EXPECT_DOUBLE_EQ(c.tau_lc, 0.25);
    EXPECT_DOUBLE_EQ(c.lc_standoff, 1.2);
    EXPECT_DOUBLE_EQ(c.lc_cooldown, 15.0);
    EXPECT_DOUBLE_EQ(c.lc_reach_dist, 0.3);
    EXPECT_NEAR(c.lc_reach_yaw, 20.0 * M_PI / 180.0, 1e-12);
    EXPECT_DOUBLE_EQ(c.lc_timeout, 30.0);
    EXPECT_DOUBLE_EQ(c.tau_obs, 0.15);
    EXPECT_DOUBLE_EQ(c.reobs_standoff, 1.5);
    EXPECT_EQ(c.num_ring_viewpoints, 8);
    EXPECT_DOUBLE_EQ(c.tau_vacuity, 0.25);
    EXPECT_EQ(c.coarse_factor, 4);
    EXPECT_DOUBLE_EQ(c.cluster_radius, 0.8);
    EXPECT_EQ(c.min_cluster_size, 2);
    EXPECT_EQ(c.max_clusters, 15);
    EXPECT_DOUBLE_EQ(c.frontier_z_below, -0.3);
    EXPECT_DOUBLE_EQ(c.frontier_z_above, 0.3);
    EXPECT_DOUBLE_EQ(c.frontier_cluster_radius, 0.5);
    EXPECT_EQ(c.min_frontier_cluster, 5);
    EXPECT_EQ(c.frontier_standoff_factors, (std::vector<double>{0.25, 0.45, 0.7}));
    EXPECT_DOUBLE_EQ(c.frontier_standoff_factor, 0.7);
    EXPECT_DOUBLE_EQ(c.dedup_dist, 0.25);
    EXPECT_NEAR(c.dedup_yaw, 20.0 * M_PI / 180.0, 1e-12);
    // Repeat discount, no-op goals, target memory.
    EXPECT_DOUBLE_EQ(c.utility.repeat_decay, 0.7);
    EXPECT_TRUE(c.utility.ig_counts_unknown);
    EXPECT_DOUBLE_EQ(c.min_goal_dist, 0.3);
    EXPECT_NEAR(c.min_goal_yaw, 20.0 * M_PI / 180.0, 1e-12);
    EXPECT_DOUBLE_EQ(c.target_memory_radius, 0.5);
    EXPECT_EQ(c.target_max_attempts, 2);
    const std::vector<double> radii = HelixPlanner().frontierStandoffRadii();
    ASSERT_EQ(radii.size(), 3u);
    EXPECT_DOUBLE_EQ(radii[0], 0.25 * 4.5);
    EXPECT_DOUBLE_EQ(radii[1], 0.45 * 4.5);
    EXPECT_DOUBLE_EQ(radii[2], 0.7 * 4.5);

    const HelixPlanner planner;
    EXPECT_DOUBLE_EQ(planner.typeBonus(Type::LOOP_CLOSURE), 0.3);
    EXPECT_DOUBLE_EQ(planner.typeBonus(Type::OBJECT_REOBSERVATION), 0.2);
    EXPECT_DOUBLE_EQ(planner.typeBonus(Type::SEMANTIC_UNCERTAINTY), 0.1);
    EXPECT_DOUBLE_EQ(planner.typeBonus(Type::FRONTIER), 0.0);

    // Enum values match hesfm/HelixGoal.msg.
    EXPECT_EQ(static_cast<int>(Type::LOOP_CLOSURE), 0);
    EXPECT_EQ(static_cast<int>(Type::OBJECT_REOBSERVATION), 1);
    EXPECT_EQ(static_cast<int>(Type::SEMANTIC_UNCERTAINTY), 2);
    EXPECT_EQ(static_cast<int>(Type::FRONTIER), 3);
    EXPECT_EQ(static_cast<int>(HelixReject::AT_ROBOT), 5);
}

TEST(HelixPlannerBlocks, RingViewpoints) {
    const Eigen::Vector3d target(0.4, -0.3, 0.7);
    const auto ring = HelixPlanner::ringViewpoints(target, 1.5, 1.25, 8);
    ASSERT_EQ(ring.size(), 8u);
    for (size_t i = 0; i < ring.size(); ++i) {
        const Eigen::Vector3d p = ring[i].translation();
        EXPECT_NEAR(horizontalDistance(p, target), 1.5, 1e-12);
        EXPECT_DOUBLE_EQ(p.z(), 1.25);
        EXPECT_NEAR(facingCosine(ring[i], target), 1.0, 1e-12);
        EXPECT_DOUBLE_EQ(ring[i].linear()(2, 2), 1.0);  // yaw only
        const double angle = 2.0 * M_PI * static_cast<double>(i) / 8.0;
        EXPECT_NEAR(p.x(), target.x() + 1.5 * std::cos(angle), 1e-12);
        EXPECT_NEAR(p.y(), target.y() + 1.5 * std::sin(angle), 1e-12);
    }
    // Radius 0: headings at the target itself.
    const auto spin = HelixPlanner::ringViewpoints(target, 0.0, 1.0, 4);
    ASSERT_EQ(spin.size(), 4u);
    std::set<long> yaws;
    for (const auto& pose : spin) {
        EXPECT_DOUBLE_EQ(pose.translation().x(), target.x());
        EXPECT_DOUBLE_EQ(pose.translation().y(), target.y());
        yaws.insert(std::lround(yawOf(pose) * 1e6));
    }
    EXPECT_GE(yaws.size(), 4u);
    // A non-positive count still gives one sample.
    EXPECT_EQ(HelixPlanner::ringViewpoints(target, 1.0, 1.0, 0).size(), 1u);

    const Eigen::Isometry3d look =
        HelixPlanner::lookAt(Eigen::Vector3d(1, 1, 2), Eigen::Vector3d(1, 3, 0));
    EXPECT_NEAR(yawOf(look), M_PI / 2, 1e-12);
    EXPECT_DOUBLE_EQ(look.translation().z(), 2.0);
}

TEST(HelixPlannerBlocks, GreedyCluster) {
    // Two groups 5 m apart and one stray point.
    std::vector<Eigen::Vector3d> points = {
        {0.0, 0.0, 0.0}, {5.0, 0.0, 0.0}, {0.3, 0.0, 0.0}, {5.2, 0.0, 0.0},
        {5.0, 0.4, 0.0}, {20.0, 0.0, 0.0}, {0.6, 0.0, 0.0}};
    auto clusters = HelixPlanner::greedyCluster(points, {}, 0.5, 2, 0);
    // (0.6,0,0) is 0.6 from the seed (0,0,0): it seeds its own cluster, which
    // is then dropped by min_size, like the stray point.
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0].members.size(), 3u);  // largest first
    EXPECT_EQ(clusters[1].members.size(), 2u);
    EXPECT_TRUE(clusters[0].seed == Eigen::Vector3d(5.0, 0.0, 0.0));
    EXPECT_NEAR(clusters[0].centroid.x(), (5.0 + 5.2 + 5.0) / 3.0, 1e-12);
    EXPECT_NEAR(clusters[0].centroid.y(), 0.4 / 3.0, 1e-12);
    EXPECT_NEAR(clusters[1].centroid.x(), 0.15, 1e-12);
    EXPECT_DOUBLE_EQ(clusters[0].mean_vacuity, 0.0);
    EXPECT_TRUE(clusters[0].weights.empty());

    // min_size 1 keeps everything; max_clusters trims the smallest.
    EXPECT_EQ(HelixPlanner::greedyCluster(points, {}, 0.5, 1, 0).size(), 4u);
    clusters = HelixPlanner::greedyCluster(points, {}, 0.5, 1, 1);
    ASSERT_EQ(clusters.size(), 1u);
    EXPECT_EQ(clusters[0].members.size(), 3u);

    // Equal sizes keep creation order.
    clusters = HelixPlanner::greedyCluster({{9, 0, 0}, {1, 0, 0}, {9.1, 0, 0}, {1.1, 0, 0}},
                                           {}, 0.5, 1, 0);
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_DOUBLE_EQ(clusters[0].seed.x(), 9.0);

    // Weighted centroid and mean weight.
    clusters = HelixPlanner::greedyCluster({{0, 0, 0}, {0.4, 0, 0}}, {0.9, 0.3}, 0.8, 2, 0);
    ASSERT_EQ(clusters.size(), 1u);
    EXPECT_NEAR(clusters[0].centroid.x(), 0.3 * 0.4 / 1.2, 1e-12);
    EXPECT_NEAR(clusters[0].mean_vacuity, 0.6, 1e-12);
    ASSERT_EQ(clusters[0].weights.size(), 2u);

    EXPECT_TRUE(HelixPlanner::greedyCluster({}, {}, 0.5, 1, 0).empty());
}

TEST(HelixPlannerBlocks, MaxPositionVariance) {
    HelixLandmark lm;
    lm.position_cov << 0.1, 0.9, 0.0,
                       0.9, 0.3, 0.0,
                       0.0, 0.0, 0.2;
    EXPECT_DOUBLE_EQ(HelixPlanner::maxPositionVariance(lm), 0.3);  // diagonal only
}

// =============================================================================
// Scoring and gates
// =============================================================================

TEST(HelixPlannerScoring, ViewpointsInWallsOrUnknownAreRejected) {
    const Scene s(false);
    const HelixPlanner planner;
    HelixReject reason = HelixReject::NONE;

    HelixCandidate c;
    c.type = Type::FRONTIER;

    c.pose = poseAt(2.05, 0.05, kRobotZ);  // inside the wall voxel
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::INVALID_VIEWPOINT);

    c.pose = poseAt(3.05, 1.85, kRobotZ);  // behind the wall: never observed
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::INVALID_VIEWPOINT);

    c.pose = poseAt(1.8, 0.05, kRobotZ);  // free, but the body touches the wall
    EXPECT_TRUE(s.occ.isFree(c.pose.translation()));
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::INVALID_VIEWPOINT);

    c.pose = poseAt(0.05, 0.05, 2.65);  // above the ceiling
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::INVALID_VIEWPOINT);

    c.pose = poseAt(0.05, 0.05, kRobotZ);  // room centre
    EXPECT_TRUE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::NONE);

    // A rejected candidate carries no stale score.
    c.pose = poseAt(2.05, 0.05, kRobotZ);
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c));
    EXPECT_DOUBLE_EQ(c.score, 0.0);
    EXPECT_DOUBLE_EQ(c.terms.total, 0.0);

    // A non-finite pose.
    c.pose = poseAt(kNaN, 0.05, kRobotZ);
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::NON_FINITE);
}

TEST(HelixPlannerScoring, RiskGate) {
    const Scene s(false);
    // 0.45 m from the east wall: the body fits (0.3 m) but the wall is inside
    // the 0.5 m clearance ball, so Risk >= 0.7.
    HelixCandidate c;
    c.pose = poseAt(1.55, 0.05, kRobotZ);
    c.type = Type::FRONTIER;
    HelixReject reason = HelixReject::NONE;

    const HelixPlanner planner;  // gate 0.85
    ASSERT_TRUE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_GE(c.terms.risk, 0.7);
    EXPECT_LE(c.terms.risk, 0.85);

    HelixPlannerConfig strict;
    strict.risk_gate = 0.5;
    EXPECT_FALSE(HelixPlanner(strict).scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_EQ(reason, HelixReject::RISK_GATE);

    // The room centre is risk free and passes even a zero gate.
    HelixPlannerConfig zero;
    zero.risk_gate = 0.0;
    c.pose = poseAt(0.05, 0.05, kRobotZ);
    EXPECT_TRUE(HelixPlanner(zero).scoreCandidate(s.view, &s.occ, s.robot, c, &reason));
    EXPECT_DOUBLE_EQ(c.terms.risk, 0.0);
}

TEST(HelixPlannerScoring, ScoreIsTotalPlusBonus) {
    const Scene s = fullScene();
    HelixPlannerConfig config = openConfig();
    config.bonus_frontier = 0.05;  // non-default, to see it applied
    HelixPlanner planner(config);
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_GE(goals.size(), 4u);
    expectConsistentStats(stats, goals.size());

    const HelixWeights& w = config.utility.weights;
    std::set<Type> seen;
    for (const auto& g : goals) {
        seen.insert(g.type);
        EXPECT_DOUBLE_EQ(g.score, g.terms.total + planner.typeBonus(g.type));
        EXPECT_NEAR(g.terms.total,
                    w.w_ig * g.terms.ig + w.w_sn * g.terms.sn + w.w_tr * g.terms.tr +
                        w.w_ur * g.terms.ur - w.w_mc * g.terms.mc -
                        w.w_risk * g.terms.risk - w.w_3d * g.terms.c3d,
                    1e-12);
        // The terms are those of the utility at that pose.
        const HelixTerms direct = planner.utility().evaluate(s.view, g.pose, s.robot, &s.occ);
        EXPECT_TRUE(sameTerms(g.terms, direct));
        // Every returned goal passed both gates and stands in known-free space.
        EXPECT_TRUE(planner.utility().viewpointValid(s.view, &s.occ, g.pose.translation()));
        EXPECT_TRUE(s.occ.isFree(g.pose.translation()));
        EXPECT_LE(g.terms.risk, config.risk_gate);
        EXPECT_DOUBLE_EQ(g.pose.translation().z(), kRobotZ);
    }
    EXPECT_EQ(seen.size(), 4u);
    EXPECT_DOUBLE_EQ(planner.typeBonus(Type::FRONTIER), 0.05);

    // Slot 0 is the preempting loop closure; the rest is in ranking order.
    EXPECT_EQ(goals.front().type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_preempted);
    for (size_t i = 2; i < goals.size(); ++i) {
        EXPECT_FALSE(HelixPlanner::rankedBefore(goals[i], goals[i - 1]));
        EXPECT_GE(goals[i - 1].score, goals[i].score);
    }
    // Ring samples outside the room were rejected, not scored.
    EXPECT_GT(stats.tier(Type::FRONTIER).rejected_invalid, 0);
    EXPECT_GT(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_invalid, 0);
}

// =============================================================================
// Arbitration: ranking, preemption, de-duplication, trimming
// =============================================================================

TEST(HelixPlannerArbitrate, RankingAndTieBreak) {
    HelixPlannerConfig config = openConfig();
    const HelixPlanner planner(config);

    std::vector<HelixCandidate> in = {
        handMade(0.5, Type::FRONTIER, -1, 3.0, 0.0, 0.0),              // 0
        handMade(0.9, Type::FRONTIER, -1, 9.0, 0.0, 0.0),              // 1
        handMade(0.5, Type::SEMANTIC_UNCERTAINTY, -1, 8.0, 0.0, 0.0),  // 2
        handMade(0.5, Type::OBJECT_REOBSERVATION, 7, 5.0, 0.0, 0.0),   // 3
        handMade(0.5, Type::OBJECT_REOBSERVATION, 4, 6.0, 0.0, 0.0),   // 4
        handMade(0.5, Type::FRONTIER, -1, 2.0, 5.0, 0.0),              // 5
        handMade(0.5, Type::FRONTIER, -1, 2.0, 4.0, 1.0),              // 6
        handMade(0.5, Type::FRONTIER, -1, 2.0, 4.0, -1.0),             // 7
    };
    // score, then type, target id, x, y, yaw.
    const std::vector<int> expected = {1, 4, 3, 2, 7, 6, 5, 0};
    const auto out = planner.arbitrate(in);
    ASSERT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_TRUE(sameCandidate(out[i], in[static_cast<size_t>(expected[i])]))
            << "rank " << i;
    }
    // The input order does not matter.
    std::reverse(in.begin(), in.end());
    EXPECT_TRUE(sameList(planner.arbitrate(in), out));
}

TEST(HelixPlannerArbitrate, LoopClosurePreemption) {
    const HelixPlanner planner(openConfig());
    const std::vector<HelixCandidate> in = {
        handMade(0.9, Type::FRONTIER, -1, 0.0, 0.0, 0.0),
        handMade(0.2, Type::LOOP_CLOSURE, 5, 2.0, 0.0, 0.0),
        handMade(0.8, Type::OBJECT_REOBSERVATION, 9, 4.0, 0.0, 0.0),
        handMade(0.1, Type::LOOP_CLOSURE, 6, 6.0, 0.0, 0.0),
    };
    HelixPlanStats stats;

    // No active goal: the best-ranked loop closure takes slot 0.
    auto out = planner.arbitrate(in, -1, &stats);
    ASSERT_EQ(out.size(), 4u);
    EXPECT_EQ(out[0].target_landmark_id, 5);
    EXPECT_TRUE(stats.lc_preempted);
    EXPECT_DOUBLE_EQ(out[1].score, 0.9);
    EXPECT_DOUBLE_EQ(out[2].score, 0.8);
    EXPECT_EQ(out[3].target_landmark_id, 6);  // the other one stays at its rank

    // Landmark 6 is active: it preempts although landmark 5 ranks higher.
    stats = HelixPlanStats();
    out = planner.arbitrate(in, 6, &stats);
    EXPECT_EQ(out[0].target_landmark_id, 6);
    EXPECT_TRUE(stats.lc_preempted);
    EXPECT_DOUBLE_EQ(out[1].score, 0.9);
    EXPECT_EQ(out[3].target_landmark_id, 5);

    // The active landmark has no candidate: nothing preempts.
    stats = HelixPlanStats();
    out = planner.arbitrate(in, 77, &stats);
    EXPECT_FALSE(stats.lc_preempted);
    EXPECT_DOUBLE_EQ(out[0].score, 0.9);

    // No loop closure at all.
    stats = HelixPlanStats();
    out = planner.arbitrate({in[0], in[2]}, -1, &stats);
    EXPECT_FALSE(stats.lc_preempted);
    EXPECT_DOUBLE_EQ(out[0].score, 0.9);
}

TEST(HelixPlannerArbitrate, DeDuplication) {
    HelixPlannerConfig config;
    config.max_goals = 0;
    const HelixPlanner planner(config);  // dedup 0.25 m and 20 deg

    const std::vector<HelixCandidate> in = {
        handMade(1.0, Type::FRONTIER, -1, 0.0, 0.0, 0.0),
        handMade(0.9, Type::SEMANTIC_UNCERTAINTY, -1, 0.2, 0.0, 0.1),  // near #0: dropped
        handMade(0.8, Type::FRONTIER, -1, 0.2, 0.0, 1.0),               // other heading: kept
        handMade(0.7, Type::FRONTIER, -1, 0.5, 0.0, 0.0),               // 0.5 m away: kept
        handMade(0.6, Type::FRONTIER, -1, 9.0, 9.0, 3.1),
        handMade(0.5, Type::OBJECT_REOBSERVATION, 2, 9.0, 9.0, -3.1),  // yaw wraps: dropped
        handMade(0.4, Type::FRONTIER, -1, 0.45, 0.0, 0.1),              // near #3: dropped
    };
    HelixPlanStats stats;
    const auto out = planner.arbitrate(in, -1, &stats);
    ASSERT_EQ(out.size(), 4u);
    EXPECT_DOUBLE_EQ(out[0].score, 1.0);
    EXPECT_DOUBLE_EQ(out[1].score, 0.8);
    EXPECT_DOUBLE_EQ(out[2].score, 0.7);
    EXPECT_DOUBLE_EQ(out[3].score, 0.6);
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_duplicate, 1);
    EXPECT_EQ(stats.tier(Type::OBJECT_REOBSERVATION).rejected_duplicate, 1);
    EXPECT_EQ(stats.tier(Type::FRONTIER).rejected_duplicate, 1);
    EXPECT_EQ(stats.tier(Type::FRONTIER).returned, 4);

    // No two returned goals are within both thresholds.
    for (size_t i = 0; i < out.size(); ++i) {
        for (size_t j = i + 1; j < out.size(); ++j) {
            const double d = (out[i].pose.translation() - out[j].pose.translation()).norm();
            const double a = yawOf(out[i].pose) - yawOf(out[j].pose);
            const double dyaw = std::fabs(std::atan2(std::sin(a), std::cos(a)));
            EXPECT_FALSE(d <= config.dedup_dist && dyaw <= config.dedup_yaw);
        }
    }

    // A preempting loop closure is never the one dropped.
    std::vector<HelixCandidate> with_lc = in;
    with_lc.push_back(handMade(-3.0, Type::LOOP_CLOSURE, 1, 0.0, 0.0, 0.0));
    const auto lc_out = planner.arbitrate(with_lc);
    ASSERT_FALSE(lc_out.empty());
    EXPECT_EQ(lc_out[0].type, Type::LOOP_CLOSURE);
    EXPECT_DOUBLE_EQ(lc_out[1].score, 0.8);  // the 1.0 and 0.9 goals duplicate slot 0

    // Disabled.
    config.dedup_dist = -1.0;
    EXPECT_EQ(HelixPlanner(config).arbitrate(in).size(), in.size());
}

TEST(HelixPlannerArbitrate, NonFiniteGuardAndTrimming) {
    HelixPlannerConfig config = openConfig();
    config.max_goals = 3;
    const HelixPlanner planner(config);

    std::vector<HelixCandidate> in;
    for (int i = 0; i < 6; ++i) {
        in.push_back(handMade(0.1 * i, Type::FRONTIER, -1, 2.0 * i, 0.0, 0.0));
    }
    in.push_back(handMade(kNaN, Type::SEMANTIC_UNCERTAINTY, -1, 20.0, 0.0, 0.0));
    in.push_back(handMade(kInf, Type::OBJECT_REOBSERVATION, 3, 22.0, 0.0, 0.0));
    in.push_back(handMade(-kInf, Type::OBJECT_REOBSERVATION, 4, 24.0, 0.0, 0.0));
    in.push_back(handMade(9.0, Type::LOOP_CLOSURE, 5, kNaN, 0.0, 0.0));

    HelixPlanStats stats;
    const auto out = planner.arbitrate(in, -1, &stats);
    ASSERT_EQ(out.size(), 3u);  // top-K
    EXPECT_DOUBLE_EQ(out[0].score, 0.5);
    EXPECT_DOUBLE_EQ(out[1].score, 0.4);
    EXPECT_DOUBLE_EQ(out[2].score, 0.3);
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_nonfinite, 1);
    EXPECT_EQ(stats.tier(Type::OBJECT_REOBSERVATION).rejected_nonfinite, 2);
    EXPECT_EQ(stats.tier(Type::LOOP_CLOSURE).rejected_nonfinite, 1);
    EXPECT_FALSE(stats.lc_preempted);
    EXPECT_EQ(stats.tier(Type::FRONTIER).returned, 3);

    config.max_goals = 1;
    EXPECT_EQ(HelixPlanner(config).arbitrate(in).size(), 1u);
    config.max_goals = 0;  // no trimming
    EXPECT_EQ(HelixPlanner(config).arbitrate(in).size(), 6u);
    EXPECT_TRUE(planner.arbitrate({}).empty());
}

// =============================================================================
// P1: loop closure
// =============================================================================

TEST(HelixPlannerP1, FiresOnlyForConfirmedLandmarksAboveTauLc) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.55, 1.0), 0.30));
    s.landmarks.push_back(makeLandmark(2, Eigen::Vector3d(1.05, -0.55, 1.0), 0.50, false));
    s.landmarks.push_back(makeLandmark(3, Eigen::Vector3d(0.55, 1.05, 1.0), 0.25));
    s.landmarks.push_back(makeLandmark(4, Eigen::Vector3d(-0.55, 1.05, 1.0), 0.10));
    s.landmarks.push_back(makeLandmark(5, Eigen::Vector3d(0.55, -1.05, 1.0), 0.2501));
    // Trace 0.39 and var(y) 0.23: a trace test would fire, the max diagonal does not.
    HelixLandmark trace = makeLandmark(6, Eigen::Vector3d(-0.55, -1.05, 1.0), 0.23);
    trace.position_cov = Eigen::Vector3d(0.08, 0.23, 0.08).asDiagonal();
    s.landmarks.push_back(trace);

    HelixPlanner planner(openConfig());
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    expectConsistentStats(stats, goals.size());

    const auto types = typesByLandmark(goals);
    const std::set<Type> lc = {Type::LOOP_CLOSURE};
    const std::set<Type> reobs = {Type::OBJECT_REOBSERVATION};
    ASSERT_EQ(types.count(1), 1u);
    EXPECT_EQ(types.at(1), lc);
    EXPECT_EQ(types.count(2), 0u);  // not confirmed
    ASSERT_EQ(types.count(3), 1u);
    EXPECT_EQ(types.at(3), reobs);  // 0.25 is not above tau_lc
    EXPECT_EQ(types.count(4), 0u);  // below both thresholds
    ASSERT_EQ(types.count(5), 1u);
    EXPECT_EQ(types.at(5), lc);
    ASSERT_EQ(types.count(6), 1u);
    EXPECT_EQ(types.at(6), reobs);

    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 2u);
    EXPECT_EQ(stats.tier(Type::LOOP_CLOSURE).proposed, 2);
    EXPECT_EQ(stats.tier(Type::LOOP_CLOSURE).generated, 2);  // direct viewpoints only
    EXPECT_EQ(goals.front().type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);
    EXPECT_EQ(stats.lc_active_landmark_id, goals.front().target_landmark_id);

    // Closed room: no frontier, and no vacuity seed in a confident map.
    EXPECT_EQ(countType(goals, Type::FRONTIER), 0u);
    EXPECT_EQ(countType(goals, Type::SEMANTIC_UNCERTAINTY), 0u);
}

TEST(HelixPlannerP1, StandoffDistanceAndFacing) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.55, 1.0), 0.30));
    s.landmarks.push_back(makeLandmark(5, Eigen::Vector3d(0.55, -1.05, 0.4), 0.40));

    HelixPlanner planner(openConfig());
    const auto goals = ofType(planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0),
                              Type::LOOP_CLOSURE);
    ASSERT_EQ(goals.size(), 2u);
    for (const auto& g : goals) {
        const HelixLandmark& lm = (g.target_landmark_id == 1) ? s.landmarks[0] : s.landmarks[1];
        const Eigen::Vector3d p = g.pose.translation();
        EXPECT_NEAR(horizontalDistance(p, lm.position), 1.2, 1e-9);
        EXPECT_DOUBLE_EQ(p.z(), s.robot.translation().z());  // robot altitude
        EXPECT_NEAR(facingCosine(g.pose, lm.position), 1.0, 1e-9);
        EXPECT_DOUBLE_EQ(g.pose.linear()(2, 2), 1.0);  // yaw only
        EXPECT_TRUE(g.target == lm.position);
        // On the robot's side: the viewpoint is on the landmark -> robot ray.
        Eigen::Vector3d to_robot = s.robot.translation() - lm.position;
        Eigen::Vector3d to_view = p - lm.position;
        to_robot.z() = 0.0;
        to_view.z() = 0.0;
        EXPECT_NEAR(to_robot.normalized().dot(to_view.normalized()), 1.0, 1e-9);
    }

    // A robot standing on the landmark: the viewpoint is along +X.
    HelixLandmarkList one = {makeLandmark(9, Eigen::Vector3d(-1.05, 0.05, 1.0), 0.30)};
    const auto unscored = planner.loopClosureCandidates(s.robot, one, 0.0);
    ASSERT_EQ(unscored.size(), 9u);  // direct + 8 ring samples
    EXPECT_TRUE(unscored[0].preferred);
    EXPECT_FALSE(unscored[1].preferred);
    EXPECT_NEAR(unscored[0].pose.translation().x(), -1.05 + 1.2, 1e-12);
    EXPECT_NEAR(unscored[0].pose.translation().y(), 0.05, 1e-12);
    EXPECT_NEAR(std::fabs(yawOf(unscored[0].pose)), M_PI, 1e-12);
    for (const auto& c : unscored) {
        EXPECT_EQ(c.type, Type::LOOP_CLOSURE);
        EXPECT_EQ(c.target_landmark_id, 9);
        EXPECT_EQ(c.group, 0);
        EXPECT_DOUBLE_EQ(c.score, 0.0);  // unscored
    }
}

TEST(HelixPlannerP1, LifecycleReachAndCooldown) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.05, 1.0), 0.30));
    s.landmarks.push_back(makeLandmark(9, Eigen::Vector3d(0.05, -1.05, 1.0), 0.20));  // P2

    // A loop closure can never win on score here: only preemption puts it on top.
    HelixPlannerConfig config = openConfig();
    config.bonus_lc = -5.0;
    HelixPlanner planner(config);
    HelixPlanStats stats;

    // t = 0: triggered, on top, becomes active.
    auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_GE(goals.size(), 2u);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_EQ(goals[0].target_landmark_id, 1);
    EXPECT_GT(goals[1].score, goals[0].score);  // true preemption
    EXPECT_TRUE(stats.lc_activated);
    EXPECT_TRUE(stats.lc_preempted);
    EXPECT_TRUE(planner.loopClosureActive());
    EXPECT_EQ(planner.activeLoopClosureLandmark(), 1);
    const Eigen::Isometry3d viewpoint = goals[0].pose;
    EXPECT_TRUE(planner.activeLoopClosureViewpoint().matrix() == viewpoint.matrix());
    EXPECT_NEAR(viewpoint.translation().x(), -0.15, 1e-9);
    EXPECT_NEAR(viewpoint.translation().y(), 0.05, 1e-9);
    // The landmark is handled by P1, so it gets no P2 goal.
    EXPECT_EQ(typesByLandmark(goals).at(1).count(Type::OBJECT_REOBSERVATION), 0u);

    // t = 2: the robot moved sideways. The same goal stays on top (a fresh
    // direct viewpoint would now be somewhere else).
    Eigen::Isometry3d robot = poseAt(-0.55, 0.85, kRobotZ, -0.5);
    goals = planner.plan(s.view, &s.occ, robot, s.landmarks, 2.0, &stats);
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(goals[0].pose.matrix() == viewpoint.matrix());
    EXPECT_FALSE(stats.lc_activated);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::NONE);
    EXPECT_EQ(stats.lc_active_landmark_id, 1);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 1u);

    // t = 4: at the viewpoint but looking 90 deg away: not reached.
    robot = poseAt(-0.15, 0.05, kRobotZ, M_PI / 2);
    goals = planner.plan(s.view, &s.occ, robot, s.landmarks, 4.0, &stats);
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(goals[0].pose.matrix() == viewpoint.matrix());
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::NONE);

    // t = 5: right heading but 0.5 m short: not reached.
    robot = poseAt(-0.65, 0.05, kRobotZ, 0.0);
    goals = planner.plan(s.view, &s.occ, robot, s.landmarks, 5.0, &stats);
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::NONE);

    // t = 6: within 0.3 m and 20 deg: reached. The cooldown starts now and
    // the landmark falls back to P2.
    robot = poseAt(-0.15 + 0.2, 0.05, kRobotZ, 0.2);
    goals = planner.plan(s.view, &s.occ, robot, s.landmarks, 6.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::REACHED);
    EXPECT_EQ(stats.lc_ended_landmark_id, 1);
    EXPECT_FALSE(stats.lc_activated);
    EXPECT_FALSE(stats.lc_preempted);
    EXPECT_EQ(stats.lc_active_landmark_id, -1);
    EXPECT_FALSE(planner.loopClosureActive());
    EXPECT_EQ(planner.activeLoopClosureLandmark(), -1);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 0u);
    EXPECT_EQ(typesByLandmark(goals).at(1).count(Type::OBJECT_REOBSERVATION), 1u);
    EXPECT_TRUE(planner.inLoopClosureCooldown(1, 6.0));
    EXPECT_FALSE(planner.inLoopClosureCooldown(9, 6.0));

    // No retrigger inside the 15 s cooldown, counted from completion (t = 6).
    for (double t : {8.0, 15.5, 20.9}) {
        goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, t, &stats);
        EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 0u) << "t = " << t;
        EXPECT_FALSE(planner.loopClosureActive());
        EXPECT_TRUE(planner.inLoopClosureCooldown(1, t));
    }

    // Retrigger after it.
    EXPECT_FALSE(planner.inLoopClosureCooldown(1, 21.1));
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 21.1, &stats);
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_EQ(goals[0].target_landmark_id, 1);
    EXPECT_TRUE(stats.lc_activated);
    EXPECT_TRUE(planner.loopClosureActive());

    // reset() forgets the active goal and every cooldown.
    robot = poseAt(-0.15, 0.05, kRobotZ, 0.0);
    planner.plan(s.view, &s.occ, robot, s.landmarks, 23.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::REACHED);
    EXPECT_TRUE(planner.inLoopClosureCooldown(1, 24.0));
    planner.reset();
    EXPECT_FALSE(planner.inLoopClosureCooldown(1, 24.0));
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 24.0, &stats);
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);
}

TEST(HelixPlannerP1, LifecycleTimeout) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.05, 1.0), 0.30));
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;

    auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 10.0, &stats);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);

    // The robot never moves. The goal stays on top for 30 s.
    for (double t : {12.0, 25.0, 39.9}) {
        goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, t, &stats);
        ASSERT_FALSE(goals.empty());
        EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE) << "t = " << t;
        EXPECT_EQ(stats.lc_ended, HelixLcEnd::NONE);
        EXPECT_FALSE(stats.lc_activated);
    }

    // 30 s after activation: given up, cooldown from now (t = 40.1).
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 40.1, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::TIMEOUT);
    EXPECT_EQ(stats.lc_ended_landmark_id, 1);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 0u);
    EXPECT_EQ(countType(goals, Type::OBJECT_REOBSERVATION), 1u);

    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 55.0, &stats);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 0u);
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 55.2, &stats);
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);
}

TEST(HelixPlannerP1, LifecycleTriggerClearsWithoutCooldown) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.05, 1.0), 0.30));
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;

    auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);

    // Re-observed: the covariance collapsed.
    HelixLandmarkList seen = {makeLandmark(1, Eigen::Vector3d(1.05, 0.05, 1.0), 0.01)};
    goals = planner.plan(s.view, &s.occ, s.robot, seen, 2.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::CLEARED);
    EXPECT_TRUE(goals.empty());
    EXPECT_FALSE(planner.loopClosureActive());
    EXPECT_FALSE(planner.inLoopClosureCooldown(1, 2.0));

    // It drifts again right away: no cooldown stands in the way.
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 4.0, &stats);
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);

    // The landmark disappears from the list: cleared as well.
    goals = planner.plan(s.view, &s.occ, s.robot, HelixLandmarkList(), 6.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::CLEARED);
    EXPECT_FALSE(planner.inLoopClosureCooldown(1, 6.0));

    // The landmark estimate jumps while the goal is active: the stored
    // viewpoint no longer stands off the landmark, so a new one is taken.
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 8.0, &stats);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    const Eigen::Isometry3d before = goals[0].pose;
    HelixLandmarkList moved = {makeLandmark(1, Eigen::Vector3d(0.05, 1.05, 1.0), 0.30)};
    goals = planner.plan(s.view, &s.occ, s.robot, moved, 10.0, &stats);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::NONE);
    EXPECT_FALSE(stats.lc_activated);  // still the same active goal
    EXPECT_FALSE(goals[0].pose.matrix() == before.matrix());
    EXPECT_NEAR(horizontalDistance(goals[0].pose.translation(), moved[0].position), 1.2, 1e-9);
    EXPECT_TRUE(planner.activeLoopClosureViewpoint().matrix() == goals[0].pose.matrix());
}

TEST(HelixPlannerP1, OnlyTheTopGoalGetsACooldown) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.55, 1.0), 0.30));
    s.landmarks.push_back(makeLandmark(2, Eigen::Vector3d(0.55, -1.05, 1.0), 0.30));
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;

    auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_EQ(countType(goals, Type::LOOP_CLOSURE), 2u);
    ASSERT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    const int first = goals[0].target_landmark_id;
    const int second = (first == 1) ? 2 : 1;
    EXPECT_EQ(planner.activeLoopClosureLandmark(), first);

    // Still two loop-closure goals; the active one stays on top.
    goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 2.0, &stats);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 2u);
    EXPECT_EQ(goals[0].target_landmark_id, first);

    // Reach the first one. Only it cools down; the second takes over at once.
    const Eigen::Isometry3d at_goal = goals[0].pose;
    goals = planner.plan(s.view, &s.occ, at_goal, s.landmarks, 4.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::REACHED);
    EXPECT_EQ(stats.lc_ended_landmark_id, first);
    EXPECT_TRUE(planner.inLoopClosureCooldown(static_cast<uint32_t>(first), 4.0));
    EXPECT_FALSE(planner.inLoopClosureCooldown(static_cast<uint32_t>(second), 4.0));
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_EQ(goals[0].target_landmark_id, second);
    EXPECT_TRUE(stats.lc_activated);
    EXPECT_EQ(countType(goals, Type::LOOP_CLOSURE), 1u);
}

TEST(HelixPlannerP1, PreviewKeepsStateAndClockReset) {
    Scene s(false);
    s.landmarks.push_back(makeLandmark(1, Eigen::Vector3d(1.05, 0.05, 1.0), 0.30));
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;

    // preview() gives what plan() would, and changes nothing.
    const auto previewed = planner.preview(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_FALSE(previewed.empty());
    EXPECT_EQ(previewed[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);
    EXPECT_FALSE(planner.loopClosureActive());
    const auto planned = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    EXPECT_TRUE(sameList(previewed, planned));
    EXPECT_TRUE(planner.loopClosureActive());

    // A preview from the goal pose does not complete the active goal.
    planner.preview(s.view, &s.occ, planned[0].pose, s.landmarks, 2.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::REACHED);
    EXPECT_TRUE(planner.loopClosureActive());
    EXPECT_FALSE(planner.inLoopClosureCooldown(1, 2.0));

    // plan() does. Then the clock jumps back (a restarted bag): state is reset.
    planner.plan(s.view, &s.occ, planned[0].pose, s.landmarks, 100.0, &stats);
    EXPECT_EQ(stats.lc_ended, HelixLcEnd::REACHED);
    EXPECT_TRUE(planner.inLoopClosureCooldown(1, 101.0));
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 50.0, &stats);
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);
    EXPECT_TRUE(stats.lc_activated);
}

TEST(HelixPlannerP1, InvalidDirectViewpointFallsBackToTheRing) {
    Scene s(false);
    // A pillar of stored cells exactly where the direct viewpoint would be.
    for (int iz = 0; iz <= 23; ++iz) {
        s.view.upsert(s.view.centerOf(key(2, 0, iz)), makeCell(2, 0.05f, 100));
    }
    s.view.finalize();
    const HelixLandmark lm = makeLandmark(1, Eigen::Vector3d(1.45, 0.05, 1.0), 0.30);
    s.landmarks.push_back(lm);

    HelixPlanner planner(openConfig());
    const Eigen::Vector3d direct(0.25, 0.05, kRobotZ);
    ASSERT_FALSE(planner.utility().viewpointValid(s.view, &s.occ, direct));
    const auto unscored = planner.loopClosureCandidates(s.robot, s.landmarks, 0.0);
    ASSERT_EQ(unscored.size(), 9u);
    EXPECT_NEAR((unscored[0].pose.translation() - direct).norm(), 0.0, 1e-9);

    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_EQ(goals.size(), 1u);
    const HelixCandidate& g = goals[0];
    EXPECT_EQ(g.type, Type::LOOP_CLOSURE);
    EXPECT_EQ(g.target_landmark_id, 1);
    EXPECT_GT((g.pose.translation() - direct).norm(), 0.5);
    EXPECT_NEAR(horizontalDistance(g.pose.translation(), lm.position), 1.2, 1e-9);
    EXPECT_NEAR(facingCosine(g.pose, lm.position), 1.0, 1e-9);
    EXPECT_TRUE(planner.utility().viewpointValid(s.view, &s.occ, g.pose.translation()));

    // Direct + 8 ring samples were tried; the ring samples at 180 deg (the
    // pillar) and at 0 / 45 / 315 deg (outside the room) are invalid.
    const HelixTierStats& t = stats.tier(Type::LOOP_CLOSURE);
    EXPECT_EQ(t.generated, 9);
    EXPECT_EQ(t.rejected_invalid, 5);
    EXPECT_EQ(t.valid, 4);
    EXPECT_EQ(t.proposed, 1);
    EXPECT_EQ(t.returned, 1);

    // It is the best of the surviving ring samples.
    int num_valid = 0;
    const double best =
        bestRingScore(planner, s, lm.position, 1.2, Type::LOOP_CLOSURE, &num_valid);
    EXPECT_EQ(num_valid, 4);
    EXPECT_DOUBLE_EQ(g.score, best);

    // The fallback viewpoint is the one kept while the goal is active.
    EXPECT_TRUE(planner.activeLoopClosureViewpoint().matrix() == g.pose.matrix());
    const auto again = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 2.0, &stats);
    ASSERT_EQ(again.size(), 1u);
    EXPECT_TRUE(again[0].pose.matrix() == g.pose.matrix());
    EXPECT_EQ(stats.tier(Type::LOOP_CLOSURE).generated, 1);  // stored viewpoint only
}

// =============================================================================
// P2: object re-observation
// =============================================================================

TEST(HelixPlannerP2, ThresholdsAndP1Exclusion) {
    Scene s(false);
    const HelixLandmark reobs = makeLandmark(10, Eigen::Vector3d(0.55, 0.55, 1.0), 0.20);
    s.landmarks.push_back(reobs);
    s.landmarks.push_back(makeLandmark(11, Eigen::Vector3d(-0.55, 0.55, 1.0), 0.15));
    s.landmarks.push_back(makeLandmark(12, Eigen::Vector3d(-0.55, -0.55, 1.0), 0.20, false));
    s.landmarks.push_back(makeLandmark(13, Eigen::Vector3d(1.05, -0.55, 1.0), 0.30));
    // Behind the east wall: every P1 viewpoint (1.2 m) is invalid, one P2
    // viewpoint (1.5 m, back inside the room) is valid.
    const HelixLandmark hidden = makeLandmark(14, Eigen::Vector3d(3.05, 0.05, 1.0), 0.30);
    s.landmarks.push_back(hidden);

    HelixPlanner planner(openConfig());
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    expectConsistentStats(stats, goals.size());

    const auto types = typesByLandmark(goals);
    const std::set<Type> lc = {Type::LOOP_CLOSURE};
    const std::set<Type> reobs_only = {Type::OBJECT_REOBSERVATION};
    ASSERT_EQ(types.count(10), 1u);
    EXPECT_EQ(types.at(10), reobs_only);
    EXPECT_EQ(types.count(11), 0u);  // 0.15 is not above tau_obs
    EXPECT_EQ(types.count(12), 0u);  // not confirmed
    ASSERT_EQ(types.count(13), 1u);
    EXPECT_EQ(types.at(13), lc);     // handled by P1: no P2 goal
    ASSERT_EQ(types.count(14), 1u);
    EXPECT_EQ(types.at(14), reobs_only);  // P1 produced nothing: P2 takes it
    EXPECT_EQ(goals.size(), 3u);

    const HelixTierStats& p1 = stats.tier(Type::LOOP_CLOSURE);
    EXPECT_EQ(p1.generated, 1 + 9);  // landmark 13 direct; landmark 14 direct + ring
    EXPECT_EQ(p1.rejected_invalid, 9);
    EXPECT_EQ(p1.proposed, 1);
    const HelixTierStats& p2 = stats.tier(Type::OBJECT_REOBSERVATION);
    EXPECT_EQ(p2.generated, 16);  // two landmarks x 8 ring samples
    EXPECT_EQ(p2.proposed, 2);

    for (const auto& g : ofType(goals, Type::OBJECT_REOBSERVATION)) {
        const HelixLandmark& lm = (g.target_landmark_id == 10) ? reobs : hidden;
        EXPECT_NEAR(horizontalDistance(g.pose.translation(), lm.position), 1.5, 1e-9);
        EXPECT_NEAR(facingCosine(g.pose, lm.position), 1.0, 1e-9);
        EXPECT_DOUBLE_EQ(g.pose.translation().z(), kRobotZ);
        // The best-utility valid viewpoint of the N_v = 8 ring samples.
        int num_valid = 0;
        const double best = bestRingScore(planner, s, lm.position, 1.5,
                                          Type::OBJECT_REOBSERVATION, &num_valid);
        EXPECT_DOUBLE_EQ(g.score, best);
        if (g.target_landmark_id == 14) {
            EXPECT_EQ(num_valid, 1);
            EXPECT_NEAR(g.pose.translation().x(), 1.55, 1e-9);
        } else {
            EXPECT_EQ(num_valid, 6);
        }
    }

    // The unscored generator honours the exclusion list.
    const auto unscored = planner.reobservationCandidates(s.robot, s.landmarks, {13});
    EXPECT_EQ(unscored.size(), 16u);
    for (const auto& c : unscored) {
        EXPECT_TRUE(c.target_landmark_id == 10 || c.target_landmark_id == 14);
        EXPECT_FALSE(c.preferred);
    }
    EXPECT_EQ(planner.reobservationCandidates(s.robot, s.landmarks, {}).size(), 24u);
}

// =============================================================================
// P3: semantic uncertainty at the coarse level
// =============================================================================

TEST(HelixPlannerP3, CoarseLevelAggregation) {
    HelixMapView view(0.1);
    const auto put = [&](int x, int y, int z, float vacuity) {
        view.upsert(view.centerOf(key(x, y, z)), makeCell(0, vacuity, 0));
    };
    put(0, 0, 0, 0.5f);
    put(3, 3, 3, 0.25f);    // same coarse cell (0,0,0)
    put(4, 0, 0, 1.0f);     // coarse (1,0,0)
    put(-1, -1, -1, 0.75f); // coarse (-1,-1,-1)
    put(-4, -4, -4, 0.25f); // coarse (-1,-1,-1)
    put(-5, 0, 0, 0.125f);  // coarse (-2,0,0)
    view.finalize();

    const auto cells = HelixPlanner::coarseCells(view, 4);
    ASSERT_EQ(cells.size(), 4u);
    // Sorted by key.
    EXPECT_TRUE(cells[0].key == key(-2, 0, 0));
    EXPECT_TRUE(cells[1].key == key(-1, -1, -1));
    EXPECT_TRUE(cells[2].key == key(0, 0, 0));
    EXPECT_TRUE(cells[3].key == key(1, 0, 0));
    EXPECT_DOUBLE_EQ(cells[0].vacuity, 0.125);
    EXPECT_DOUBLE_EQ(cells[1].vacuity, 0.5);
    EXPECT_DOUBLE_EQ(cells[2].vacuity, 0.375);  // mean of its two fine cells
    EXPECT_DOUBLE_EQ(cells[3].vacuity, 1.0);
    EXPECT_EQ(cells[1].num_cells, 2);
    EXPECT_EQ(cells[3].num_cells, 1);
    // Coarse voxel centres: 0.4 m cells with origin 0.
    EXPECT_NEAR((cells[2].center - Eigen::Vector3d(0.2, 0.2, 0.2)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((cells[1].center - Eigen::Vector3d(-0.2, -0.2, -0.2)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((cells[0].center - Eigen::Vector3d(-0.6, 0.2, 0.2)).norm(), 0.0, 1e-12);

    // Factor 1 is the fine level.
    EXPECT_EQ(HelixPlanner::coarseCells(view, 1).size(), view.size());
}

TEST(HelixPlannerP3, SeedsThresholdAndMinClusterSize) {
    HelixMapView view(0.1);
    const auto putCoarse = [&](int cx, int cy, int cz, float vacuity) {
        // One fine cell is enough to define the coarse cell's mean.
        view.upsert(view.centerOf(key(4 * cx, 4 * cy, 4 * cz)), makeCell(0, vacuity, 0));
    };
    putCoarse(0, 0, 0, 0.9f);
    putCoarse(1, 0, 0, 0.5f);    // 0.4 m from the first: same cluster
    putCoarse(10, 0, 0, 0.25f);  // exactly tau: not a seed (strict)
    putCoarse(11, 0, 0, 0.25f);
    putCoarse(20, 0, 0, 0.8f);   // isolated seed: below min_cluster_size
    putCoarse(30, 0, 0, 0.1f);
    view.finalize();

    const HelixPlanner planner;
    size_t num_seeds = 0;
    const auto clusters = planner.clusterVacuity(view, &num_seeds);
    EXPECT_EQ(num_seeds, 3u);
    ASSERT_EQ(clusters.size(), 1u);
    const HelixCluster& c = clusters[0];
    ASSERT_EQ(c.members.size(), 2u);
    // Seeds are taken in descending vacuity: the 0.9 cell seeds the cluster.
    EXPECT_NEAR((c.seed - Eigen::Vector3d(0.2, 0.2, 0.2)).norm(), 0.0, 1e-12);
    // Vacuity-weighted centroid and mean vacuity.
    const double w0 = static_cast<double>(0.9f), w1 = 0.5;
    EXPECT_NEAR(c.centroid.x(), (w0 * 0.2 + w1 * 0.6) / (w0 + w1), 1e-9);
    EXPECT_NEAR(c.centroid.y(), 0.2, 1e-12);
    EXPECT_NEAR(c.mean_vacuity, (w0 + w1) / 2.0, 1e-9);

    // min_cluster_size is counted in coarse cells.
    HelixPlannerConfig config;
    config.min_cluster_size = 1;
    EXPECT_EQ(HelixPlanner(config).clusterVacuity(view).size(), 2u);
    config.min_cluster_size = 3;
    EXPECT_TRUE(HelixPlanner(config).clusterVacuity(view).empty());

    // A coarse cell is judged by the MEAN of its fine cells: one hot fine
    // cell among confident ones does not make a seed.
    HelixMapView diluted(0.1);
    for (int cx = 0; cx < 2; ++cx) {
        diluted.upsert(diluted.centerOf(key(4 * cx, 0, 0)), makeCell(0, 0.9f, 0));
        for (int i = 1; i < 4; ++i) {
            diluted.upsert(diluted.centerOf(key(4 * cx + i, 0, 0)), makeCell(0, 0.0f, 0));
        }
    }
    diluted.finalize();
    EXPECT_TRUE(planner.clusterVacuity(diluted, &num_seeds).empty());  // mean 0.225
    EXPECT_EQ(num_seeds, 0u);
    config = HelixPlannerConfig();
    config.coarse_factor = 1;  // on the fine level the hot cells are seeds
    HelixPlanner(config).clusterVacuity(diluted, &num_seeds);
    EXPECT_EQ(num_seeds, 2u);
}

TEST(HelixPlannerP3, GoalAtTheHighVacuityPatch) {
    const Scene s(false, true);
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    expectConsistentStats(stats, goals.size());

    EXPECT_EQ(stats.num_high_vacuity_cells, 4u);  // coarse cells
    EXPECT_EQ(stats.num_vacuity_clusters, 1u);
    ASSERT_EQ(goals.size(), 1u);
    const HelixCandidate& g = goals[0];
    EXPECT_EQ(g.type, Type::SEMANTIC_UNCERTAINTY);
    EXPECT_EQ(g.target_landmark_id, -1);
    EXPECT_NEAR(g.target_vacuity, 0.9, 1e-6);
    EXPECT_NEAR((g.target - Eigen::Vector3d(-2.2, 0.0, 1.2)).norm(), 0.0, 1e-6);
    EXPECT_NEAR(horizontalDistance(g.pose.translation(), g.target), 1.5, 1e-9);
    EXPECT_NEAR(facingCosine(g.pose, g.target), 1.0, 1e-9);
    EXPECT_GT(g.terms.ig, 0.0);  // it sees the uncertain cells
    EXPECT_DOUBLE_EQ(g.score, bestRingScore(planner, s, g.target, 1.5,
                                            Type::SEMANTIC_UNCERTAINTY));
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).generated, 8);
    EXPECT_GT(stats.total_map_vacuity, 0.0);
    EXPECT_NEAR(stats.mean_cell_vacuity, stats.total_map_vacuity / s.view.size(), 1e-12);

    // The same patch at vacuity 0.25 (= tau, not above): no seed, no goal.
    Scene calm(false);
    auto cells = shellCells(false);
    addWestPatch(cells, 0.25f);
    calm.view.clear();
    fill(calm.view, cells);
    EXPECT_TRUE(planner.plan(calm.view, &calm.occ, calm.robot, {}, 2.0, &stats).empty());
    EXPECT_EQ(stats.num_high_vacuity_cells, 0u);
}

TEST(HelixPlannerP3, ClustersDoNotDependOnInsertionOrder) {
    // The room shell with a seeded random vacuity on every cell.
    auto cells = shellCells(true);
    std::mt19937 rng(20261113u);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (auto& entry : cells) {
        // Patchy: vacuity is high in some 0.8 m blocks, low elsewhere.
        const int block = (entry.first.x + 64) / 8 + 3 * ((entry.first.y + 64) / 8) +
                          5 * ((entry.first.z + 64) / 8);
        const float base = (block % 3 == 0) ? 0.55f : 0.1f;
        entry.second.vacuity = std::min(1.0f, base + 0.4f * uniform(rng));
    }
    auto shuffled = cells;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);

    HelixMapView a(0.1), b(0.1);
    fill(a, cells);
    fill(b, shuffled);
    ASSERT_EQ(a.size(), b.size());

    // The two views really iterate in different orders.
    bool same_order = true;
    for (auto ia = a.cells().begin(), ib = b.cells().begin(); ia != a.cells().end();
         ++ia, ++ib) {
        if (!(ia->first == ib->first)) {
            same_order = false;
            break;
        }
    }
    EXPECT_FALSE(same_order) << "the shuffle did not change the hash iteration order";

    const HelixPlanner planner(openConfig());
    size_t seeds_a = 0, seeds_b = 0;
    const auto ca = planner.clusterVacuity(a, &seeds_a);
    const auto cb = planner.clusterVacuity(b, &seeds_b);
    EXPECT_GT(seeds_a, 20u);
    EXPECT_EQ(seeds_a, seeds_b);
    ASSERT_GE(ca.size(), 3u);
    ASSERT_EQ(ca.size(), cb.size());
    for (size_t i = 0; i < ca.size(); ++i) {
        EXPECT_TRUE(ca[i].seed == cb[i].seed);
        EXPECT_TRUE(ca[i].centroid == cb[i].centroid);  // bitwise
        EXPECT_EQ(ca[i].mean_vacuity, cb[i].mean_vacuity);
        ASSERT_EQ(ca[i].members.size(), cb[i].members.size());
        for (size_t j = 0; j < ca[i].members.size(); ++j) {
            EXPECT_TRUE(ca[i].members[j] == cb[i].members[j]);
            EXPECT_EQ(ca[i].weights[j], cb[i].weights[j]);
        }
    }

    const auto coarse_a = HelixPlanner::coarseCells(a, 4);
    const auto coarse_b = HelixPlanner::coarseCells(b, 4);
    ASSERT_EQ(coarse_a.size(), coarse_b.size());
    for (size_t i = 0; i < coarse_a.size(); ++i) {
        EXPECT_TRUE(coarse_a[i].key == coarse_b[i].key);
        EXPECT_EQ(coarse_a[i].vacuity, coarse_b[i].vacuity);
    }

    // And so are the goals of a whole cycle.
    HelixOccupancy occ;
    carveRoom(occ, true);
    const Eigen::Isometry3d robot = poseAt(-1.05, 0.05, kRobotZ);
    HelixPlanner pa(openConfig()), pb(openConfig());
    const auto ga = pa.plan(a, &occ, robot, {}, 0.0);
    const auto gb = pb.plan(b, &occ, robot, {}, 0.0);
    EXPECT_GE(countType(ga, Type::SEMANTIC_UNCERTAINTY), 3u);
    EXPECT_TRUE(sameList(ga, gb));
}

// =============================================================================
// P4: frontiers
// =============================================================================

TEST(HelixPlannerP4, NoFrontierInAClosedRoom) {
    const Scene s(false);
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    EXPECT_TRUE(goals.empty());
    EXPECT_EQ(stats.num_frontier_cells, 0u);
    EXPECT_EQ(stats.num_frontier_clusters, 0u);
    EXPECT_FALSE(stats.legacy_frontiers_used);
    EXPECT_EQ(stats.tier(Type::FRONTIER).generated, 0);
    EXPECT_TRUE(planner.frontierCandidates(s.view, &s.occ, s.robot).empty());

    // Without the free-space layer the legacy surface rule runs, and it calls
    // every floor voxel of the closed room a frontier (40 x 40).
    planner.plan(s.view, nullptr, s.robot, s.landmarks, 2.0, &stats);
    EXPECT_TRUE(stats.legacy_frontiers_used);
    EXPECT_EQ(stats.num_frontier_cells, 1600u);
    EXPECT_GT(stats.num_frontier_clusters, 0u);
    EXPECT_GT(stats.tier(Type::FRONTIER).generated, 0);
}

TEST(HelixPlannerP4, FrontiersOnlyAtTheRoomOpening) {
    const Scene s(true);
    HelixPlannerConfig one_radius = openConfig();
    one_radius.frontier_standoff_factors = {0.7};
    HelixPlanner planner(one_radius);
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    expectConsistentStats(stats, goals.size());

    EXPECT_FALSE(stats.legacy_frontiers_used);
    EXPECT_GT(stats.num_frontier_cells, 0u);
    EXPECT_GE(stats.num_frontier_clusters, 1u);
    EXPECT_LE(stats.num_frontier_clusters, 15u);

    // Every frontier voxel is beyond the door plane, inside the altitude band.
    size_t num_cells = 0;
    bool legacy = true;
    const auto clusters = planner.clusterFrontiers(s.view, &s.occ, kRobotZ, &num_cells, &legacy);
    EXPECT_FALSE(legacy);
    EXPECT_EQ(num_cells, stats.num_frontier_cells);
    EXPECT_EQ(clusters.size(), stats.num_frontier_clusters);
    for (const auto& p : s.occ.frontierVoxels(kRobotZ - 0.3, kRobotZ + 0.3)) {
        EXPECT_GT(p.x(), 2.0) << "frontier inside the room at " << p.transpose();
        EXPECT_GE(p.z(), kRobotZ - 0.3 - 1e-9);
        EXPECT_LE(p.z(), kRobotZ + 0.3 + 1e-9);
    }
    for (size_t i = 0; i < clusters.size(); ++i) {
        EXPECT_GE(clusters[i].members.size(), 5u);
        EXPECT_GT(clusters[i].centroid.x(), 2.0);
        if (i > 0) {
            EXPECT_GE(clusters[i - 1].members.size(), clusters[i].members.size());
        }
        for (const auto& m : clusters[i].members) {
            EXPECT_LE((m - clusters[i].seed).norm(), 0.5 + 1e-12);
        }
    }

    // Frontier goals exist, look at the opening from a valid pose.
    ASSERT_GE(goals.size(), 1u);
    const double standoff = 0.7 * planner.config().utility.sensor.range;
    for (const auto& g : goals) {
        EXPECT_EQ(g.type, Type::FRONTIER);
        EXPECT_EQ(g.target_landmark_id, -1);
        EXPECT_GT(g.target.x(), 2.0);
        EXPECT_NEAR(horizontalDistance(g.pose.translation(), g.target), standoff, 1e-9);
        EXPECT_NEAR(facingCosine(g.pose, g.target), 1.0, 1e-9);
        EXPECT_TRUE(s.occ.isFree(g.pose.translation()));
        EXPECT_TRUE(planner.utility().viewpointValid(s.view, &s.occ, g.pose.translation()));
    }
    EXPECT_EQ(static_cast<size_t>(stats.tier(Type::FRONTIER).generated),
              8 * stats.num_frontier_clusters);

    // The default radii, 0.25, 0.45 and 0.7 x the sensor range: one group per
    // cluster, 8 samples per radius, and the best viewpoint of a cluster wins.
    HelixPlanner defaults(openConfig());
    EXPECT_EQ(defaults.frontierCandidates(s.view, &s.occ, s.robot).size(), 24 * clusters.size());
    const auto default_goals = defaults.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    expectConsistentStats(stats, default_goals.size());
    EXPECT_GE(default_goals.size(), goals.size());
    EXPECT_LE(default_goals.size(), clusters.size());
    for (const auto& g : default_goals) {
        const double radius = horizontalDistance(g.pose.translation(), g.target);
        EXPECT_TRUE(std::fabs(radius - 1.125) < 1e-9 || std::fabs(radius - 2.025) < 1e-9 ||
                    std::fabs(radius - 3.15) < 1e-9)
            << radius;
        EXPECT_NEAR(facingCosine(g.pose, g.target), 1.0, 1e-9);
        // No single radius does better for that cluster.
        for (double r : {1.125, 2.025, 3.15}) {
            EXPECT_GE(g.score, bestRingScore(defaults, s, g.target, r, Type::FRONTIER));
        }
    }

    // Several standoff radii: one group per cluster, 8 samples per radius.
    HelixPlannerConfig config = openConfig();
    config.frontier_standoff_factors = {0.2, 0.4, 0.7};
    HelixPlanner multi(config);
    const auto unscored = multi.frontierCandidates(s.view, &s.occ, s.robot);
    EXPECT_EQ(unscored.size(), 24 * clusters.size());
    const auto multi_goals = multi.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    EXPECT_LE(multi_goals.size(), clusters.size());  // still one goal per cluster
    EXPECT_GE(multi_goals.size(), goals.size());
    std::set<long> radii;
    for (const auto& g : multi_goals) {
        radii.insert(std::lround(horizontalDistance(g.pose.translation(), g.target) * 1e6));
    }
    for (long r : radii) {
        EXPECT_TRUE(r == std::lround(0.9e6) || r == std::lround(1.8e6) ||
                    r == std::lround(3.15e6));
    }
    // An empty list falls back to the scalar factor (default 0.7).
    config.frontier_standoff_factors.clear();
    EXPECT_TRUE(sameList(HelixPlanner(config).plan(s.view, &s.occ, s.robot, {}, 0.0), goals));
    config.frontier_standoff_factor = 0.4;
    const auto fallback = HelixPlanner(config).frontierStandoffRadii();
    ASSERT_EQ(fallback.size(), 1u);
    EXPECT_DOUBLE_EQ(fallback[0], 0.4 * config.utility.sensor.range);
    // A usable list wins over the scalar; unusable entries are skipped.
    config.frontier_standoff_factors = {kNaN, 0.2, -1.0, 0.7};
    const auto listed = HelixPlanner(config).frontierStandoffRadii();
    ASSERT_EQ(listed.size(), 2u);
    EXPECT_DOUBLE_EQ(listed[0], 0.2 * config.utility.sensor.range);
    EXPECT_DOUBLE_EQ(listed[1], 0.7 * config.utility.sensor.range);

    // A robot far above or below the opening has no frontier in its band.
    EXPECT_TRUE(planner.clusterFrontiers(s.view, &s.occ, 6.0, &num_cells).empty());
    EXPECT_EQ(num_cells, 0u);
}

// =============================================================================
// Whole cycle
// =============================================================================

TEST(HelixPlannerCycle, EachEnableFlagRemovesExactlyItsTier) {
    const Scene s = fullScene();
    HelixPlanner full(openConfig());
    const auto all = full.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    const std::vector<Type> types = {Type::LOOP_CLOSURE, Type::OBJECT_REOBSERVATION,
                                     Type::SEMANTIC_UNCERTAINTY, Type::FRONTIER};
    for (Type t : types) {
        ASSERT_GE(countType(all, t), 1u) << "tier " << static_cast<int>(t);
    }
    EXPECT_EQ(countType(all, Type::LOOP_CLOSURE), 1u);
    EXPECT_EQ(countType(all, Type::OBJECT_REOBSERVATION), 1u);

    for (Type off : types) {
        SCOPED_TRACE(::testing::Message() << "disabled tier " << static_cast<int>(off));
        HelixPlannerConfig config = openConfig();
        config.enable_p1 = off != Type::LOOP_CLOSURE;
        config.enable_p2 = off != Type::OBJECT_REOBSERVATION;
        config.enable_p3 = off != Type::SEMANTIC_UNCERTAINTY;
        config.enable_p4 = off != Type::FRONTIER;
        HelixPlanner planner(config);
        HelixPlanStats stats;
        const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);

        EXPECT_EQ(countType(goals, off), 0u);
        EXPECT_EQ(stats.tier(off).generated, 0);
        for (Type keep : types) {
            if (keep == off) continue;
            auto expected = ofType(all, keep);
            auto got = ofType(goals, keep);
            if (off == Type::LOOP_CLOSURE && keep == Type::OBJECT_REOBSERVATION) {
                // Without P1 the drifted landmark is re-observed by P2 instead.
                ASSERT_EQ(got.size(), 2u);
                EXPECT_EQ(typesByLandmark(goals).at(1).count(Type::OBJECT_REOBSERVATION), 1u);
                got.erase(std::remove_if(got.begin(), got.end(),
                                         [](const HelixCandidate& c) {
                                             return c.target_landmark_id == 1;
                                         }),
                          got.end());
            }
            EXPECT_TRUE(sameList(expected, got)) << "tier " << static_cast<int>(keep);
        }
        if (off == Type::LOOP_CLOSURE) {
            EXPECT_FALSE(planner.loopClosureActive());
            EXPECT_FALSE(stats.lc_preempted);
        }
    }

    // Everything off: nothing.
    HelixPlannerConfig none = openConfig();
    none.enable_p1 = none.enable_p2 = none.enable_p3 = none.enable_p4 = false;
    EXPECT_TRUE(HelixPlanner(none).plan(s.view, &s.occ, s.robot, s.landmarks, 0.0).empty());
}

TEST(HelixPlannerCycle, DuplicateGoalsAcrossTiersAreDropped) {
    // A landmark sitting exactly at the centroid of a vacuity cluster: P2 and
    // P3 ring the same point and pick the same viewpoint.
    Scene s(false, true);
    const auto clusters = HelixPlanner().clusterVacuity(s.view);
    ASSERT_EQ(clusters.size(), 1u);
    s.landmarks.push_back(makeLandmark(7, clusters[0].centroid, 0.20));

    HelixPlanner loose(openConfig());  // no de-duplication
    const auto both = loose.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_EQ(both.size(), 2u);
    EXPECT_EQ(both[0].type, Type::OBJECT_REOBSERVATION);
    EXPECT_EQ(both[1].type, Type::SEMANTIC_UNCERTAINTY);
    EXPECT_TRUE(both[0].pose.matrix() == both[1].pose.matrix());  // the audited duplicate
    EXPECT_NEAR(both[0].score - both[1].score, 0.1, 1e-12);       // bonus 0.2 vs 0.1

    HelixPlannerConfig config = openConfig();
    config.dedup_dist = 0.25;
    HelixPlanner planner(config);
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_EQ(goals.size(), 1u);
    EXPECT_TRUE(sameCandidate(goals[0], both[0]));  // the better-ranked one is kept
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_duplicate, 1);
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).returned, 0);
    EXPECT_EQ(stats.tier(Type::OBJECT_REOBSERVATION).returned, 1);
    expectConsistentStats(stats, goals.size());
}

TEST(HelixPlannerCycle, NonFiniteInputsGiveNoGoals) {
    const Scene s = fullScene();
    HelixPlanStats stats;

    // A NaN weight makes every utility NaN: all candidates are discarded.
    HelixPlannerConfig config = openConfig();
    config.utility.weights.w_mc = kNaN;
    HelixPlanner broken(config);
    EXPECT_TRUE(broken.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats).empty());
    EXPECT_TRUE(stats.input_valid);
    int nonfinite = 0, valid = 0;
    for (const auto& t : stats.tiers) {
        nonfinite += t.rejected_nonfinite;
        valid += t.valid;
    }
    EXPECT_GT(nonfinite, 0);
    EXPECT_EQ(valid, 0);
    expectConsistentStats(stats, 0);
    EXPECT_FALSE(broken.loopClosureActive());

    // A non-finite robot pose or time: nothing is planned, state untouched.
    HelixPlanner planner(openConfig());
    Eigen::Isometry3d bad = s.robot;
    bad.translation().x() = kNaN;
    EXPECT_TRUE(planner.plan(s.view, &s.occ, bad, s.landmarks, 0.0, &stats).empty());
    EXPECT_FALSE(stats.input_valid);
    bad = s.robot;
    bad.linear()(0, 0) = kInf;
    EXPECT_TRUE(planner.plan(s.view, &s.occ, bad, s.landmarks, 0.0, &stats).empty());
    EXPECT_FALSE(stats.input_valid);
    EXPECT_TRUE(planner.plan(s.view, &s.occ, s.robot, s.landmarks, kNaN, &stats).empty());
    EXPECT_FALSE(stats.input_valid);
    EXPECT_FALSE(planner.loopClosureActive());

    // A landmark with a NaN position is skipped; the others are unaffected.
    const auto clean = planner.preview(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    HelixLandmarkList with_nan = s.landmarks;
    with_nan.push_back(makeLandmark(50, Eigen::Vector3d(kNaN, 0.0, 1.0), 0.40));
    HelixLandmark nan_cov = makeLandmark(51, Eigen::Vector3d(0.05, 0.05, 1.0), 0.40);
    nan_cov.position_cov.setConstant(kNaN);
    with_nan.push_back(nan_cov);
    const auto goals = planner.plan(s.view, &s.occ, s.robot, with_nan, 0.0, &stats);
    EXPECT_TRUE(stats.input_valid);
    EXPECT_TRUE(sameList(goals, clean));
    EXPECT_GT(stats.tier(Type::LOOP_CLOSURE).rejected_nonfinite, 0);
    for (const auto& g : goals) {
        EXPECT_TRUE(std::isfinite(g.score));
        EXPECT_TRUE(g.pose.matrix().allFinite());
    }

    // An empty map and no landmarks: no goals, no crash.
    HelixMapView empty(0.1);
    empty.finalize();
    EXPECT_TRUE(planner.plan(empty, nullptr, s.robot, {}, 2.0, &stats).empty());
    EXPECT_DOUBLE_EQ(stats.mean_cell_vacuity, 1.0);
}

TEST(HelixPlannerCycle, TopKTrimming) {
    const Scene s = fullScene();
    HelixPlanner open(openConfig());
    const auto all = open.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_GE(all.size(), 4u);

    for (int k : {1, 2, 3}) {
        HelixPlannerConfig config = openConfig();
        config.max_goals = k;
        HelixPlanner planner(config);
        HelixPlanStats stats;
        const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
        ASSERT_EQ(goals.size(), static_cast<size_t>(k));
        for (size_t i = 0; i < goals.size(); ++i) {
            EXPECT_TRUE(sameCandidate(goals[i], all[i]));  // the first K of the full list
        }
        EXPECT_EQ(goals[0].type, Type::LOOP_CLOSURE);  // the preempting goal survives
        expectConsistentStats(stats, goals.size());
    }

    // The default keeps at most 10.
    HelixPlanner standard;
    EXPECT_LE(standard.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0).size(), 10u);
}

TEST(HelixPlannerCycle, IdenticalRunsGiveIdenticalOutput) {
    std::vector<std::vector<HelixCandidate>> runs[2];
    for (auto& run : runs) {
        // Everything is rebuilt from scratch for each run.
        const Scene s = fullScene();
        HelixPlanner planner;  // default config: de-duplication and top-10
        Eigen::Isometry3d robot = s.robot;
        for (int step = 0; step < 4; ++step) {
            const auto goals = planner.plan(s.view, &s.occ, robot, s.landmarks, 2.0 * step);
            run.push_back(goals);
            if (!goals.empty()) {
                robot = goals.front().pose;  // go to the top goal
            }
        }
    }
    ASSERT_EQ(runs[0].size(), runs[1].size());
    for (size_t i = 0; i < runs[0].size(); ++i) {
        EXPECT_FALSE(runs[0][i].empty());
        EXPECT_TRUE(sameList(runs[0][i], runs[1][i])) << "cycle " << i;
    }

    // The landmark order in the input does not matter either.
    Scene s = fullScene();
    HelixPlanner a(openConfig()), b(openConfig());
    const auto forward = a.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    std::reverse(s.landmarks.begin(), s.landmarks.end());
    EXPECT_TRUE(sameList(forward, b.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));

    // setConfig() changes behaviour and keeps the loop-closure state.
    ASSERT_TRUE(a.loopClosureActive());
    HelixPlannerConfig config = a.config();
    config.max_goals = 1;
    a.setConfig(config);
    EXPECT_TRUE(a.loopClosureActive());
    EXPECT_EQ(a.plan(s.view, &s.occ, s.robot, s.landmarks, 2.0).size(), 1u);
}

// =============================================================================
// No-op goals (AT_ROBOT)
// =============================================================================

TEST(HelixPlannerScoring, AGoalAtTheRobotPoseIsRejected) {
    const Scene s(false);
    const Eigen::Vector3d r = s.robot.translation();
    const double deg = M_PI / 180.0;
    HelixPlanner planner(openConfig());
    const auto score = [&](const HelixPlanner& p, const Eigen::Isometry3d& pose, Type type,
                           HelixReject* why) {
        HelixCandidate c;
        c.pose = pose;
        c.type = type;
        const bool ok = p.scoreCandidate(s.view, &s.occ, s.robot, c, why);
        if (!ok) {
            EXPECT_EQ(c.score, 0.0);
        }
        return ok;
    };
    HelixReject why = HelixReject::NONE;

    // The robot's own pose, and a pose nearer than 0.3 m AND 20 deg.
    for (Type type : {Type::OBJECT_REOBSERVATION, Type::SEMANTIC_UNCERTAINTY, Type::FRONTIER}) {
        EXPECT_FALSE(score(planner, s.robot, type, &why));
        EXPECT_EQ(why, HelixReject::AT_ROBOT);
        EXPECT_FALSE(score(planner, poseAt(r.x() + 0.29, r.y(), r.z(), 19.0 * deg), type, &why));
        EXPECT_EQ(why, HelixReject::AT_ROBOT);
        EXPECT_FALSE(score(planner, poseAt(r.x(), r.y() - 0.2, r.z(), -19.0 * deg), type, &why));
        EXPECT_EQ(why, HelixReject::AT_ROBOT);
        // Far enough in one of the two: a real goal.
        EXPECT_TRUE(score(planner, poseAt(r.x() + 0.31, r.y(), r.z(), 0.0), type, &why));
        EXPECT_EQ(why, HelixReject::NONE);
        EXPECT_TRUE(score(planner, poseAt(r.x(), r.y(), r.z(), 21.0 * deg), type, &why));
        EXPECT_TRUE(score(planner, poseAt(r.x(), r.y(), r.z(), M_PI), type, &why));
    }
    // A loop-closure goal ends through its own reach test: it is exempt.
    EXPECT_TRUE(score(planner, s.robot, Type::LOOP_CLOSURE, &why));
    EXPECT_EQ(why, HelixReject::NONE);

    // min_goal_dist <= 0 switches the filter off; the yaw limit is a parameter.
    HelixPlannerConfig config = openConfig();
    config.min_goal_dist = 0.0;
    EXPECT_TRUE(score(HelixPlanner(config), s.robot, Type::FRONTIER, &why));
    config.min_goal_dist = -1.0;
    EXPECT_TRUE(score(HelixPlanner(config), s.robot, Type::FRONTIER, &why));
    config.min_goal_dist = 0.5;
    config.min_goal_yaw = 4.0;  // any yaw
    EXPECT_FALSE(score(HelixPlanner(config), poseAt(r.x() + 0.45, r.y(), r.z(), M_PI),
                       Type::FRONTIER, &why));
    EXPECT_EQ(why, HelixReject::AT_ROBOT);
    EXPECT_TRUE(score(HelixPlanner(config), poseAt(r.x() + 0.55, r.y(), r.z(), M_PI),
                      Type::FRONTIER, &why));
    // The pose test comes before the validity test: a pose at the robot that
    // is also inside a wall counts as AT_ROBOT.
    const Eigen::Isometry3d in_wall = poseAt(-2.05, 0.05, kRobotZ);
    HelixCandidate c;
    c.pose = in_wall;
    c.type = Type::FRONTIER;
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, in_wall, c, &why));
    EXPECT_EQ(why, HelixReject::AT_ROBOT);
    EXPECT_FALSE(planner.scoreCandidate(s.view, &s.occ, s.robot, c, &why));
    EXPECT_EQ(why, HelixReject::INVALID_VIEWPOINT);
}

// The robot stands on the ring of an uncertain patch and faces it. Without
// the filter the best viewpoint is the pose it already has (no motion cost);
// with it that viewpoint is counted as AT_ROBOT and another one is proposed.
TEST(HelixPlannerCycle, TheRobotIsNotSentToWhereItStands) {
    Scene s(false, true);
    s.robot = poseAt(-0.7, 0.0, kRobotZ, M_PI);  // ring sample 0 of the west patch
    HelixPlanStats stats;

    HelixPlannerConfig hover = openConfig();
    hover.min_goal_dist = 0.0;
    const auto stay = HelixPlanner(hover).plan(s.view, &s.occ, s.robot, {}, 0.0, &stats);
    expectConsistentStats(stats, stay.size());
    ASSERT_EQ(stay.size(), 1u);
    EXPECT_EQ(stay[0].type, Type::SEMANTIC_UNCERTAINTY);
    EXPECT_LT((stay[0].pose.translation() - s.robot.translation()).norm(), 1e-5);
    EXPECT_NEAR(std::fabs(yawOf(stay[0].pose)), M_PI, 1e-5);
    EXPECT_NEAR(stay[0].terms.mc, 0.0, 1e-5);
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_at_robot, 0);

    HelixPlanner planner(openConfig());
    const auto move = planner.plan(s.view, &s.occ, s.robot, {}, 0.0, &stats);
    expectConsistentStats(stats, move.size());
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).generated, 8);
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).rejected_at_robot, 1);
    ASSERT_EQ(move.size(), 1u);
    EXPECT_EQ(move[0].type, Type::SEMANTIC_UNCERTAINTY);
    EXPECT_NEAR((move[0].target - stay[0].target).norm(), 0.0, 1e-12);  // the same patch
    const double dist = (move[0].pose.translation() - s.robot.translation()).norm();
    EXPECT_GT(dist, 0.3);
    EXPECT_GT(move[0].terms.mc, 0.0);
    EXPECT_LT(move[0].score, stay[0].score);  // the no-op goal was the best-scoring one
}

// =============================================================================
// Target memory
// =============================================================================

TEST(HelixTargetMemoryBlocks, AttemptsAndTheTwoRules) {
    HelixTargetMemory m;
    EXPECT_DOUBLE_EQ(m.radius(), 0.5);
    EXPECT_EQ(m.maxAttempts(), 2);
    EXPECT_TRUE(m.enabled());
    const Eigen::Vector3d a(1.0, 1.0, 1.0);
    EXPECT_FALSE(m.blocked(a));
    EXPECT_EQ(m.attempts(a), 0);
    EXPECT_EQ(m.size(), 0u);

    // Rule 1: attempts. A point within the radius is the same target.
    EXPECT_EQ(m.note(a), 1);
    EXPECT_FALSE(m.blocked(a));
    EXPECT_EQ(m.attempts(a), 1);
    EXPECT_EQ(m.note(a + Eigen::Vector3d(0.4, 0.0, 0.0)), 2);
    EXPECT_EQ(m.size(), 1u);
    EXPECT_TRUE(m.entries()[0].position == a);  // the anchor does not move
    EXPECT_TRUE(m.blocked(a));
    EXPECT_TRUE(m.blocked(a + Eigen::Vector3d(0.0, 0.5, 0.0)));    // on the radius
    EXPECT_FALSE(m.blocked(a + Eigen::Vector3d(0.0, 0.51, 0.0)));
    EXPECT_FALSE(m.blocked(a + Eigen::Vector3d(0.3, 0.3, 0.3)));   // 0.52 m in 3D
    EXPECT_EQ(m.numBlocked(), 1u);

    // Outside the radius: another target with its own count.
    const Eigen::Vector3d b = a + Eigen::Vector3d(2.0, 0.0, 0.0);
    EXPECT_EQ(m.note(b), 1);
    EXPECT_EQ(m.size(), 2u);
    EXPECT_FALSE(m.blocked(b));

    // Rule 2: a refused target is blocked at once, new or known.
    const Eigen::Vector3d c(5.0, 5.0, 1.0);
    m.block(c);
    EXPECT_EQ(m.size(), 3u);
    EXPECT_TRUE(m.blocked(c));
    EXPECT_EQ(m.attempts(c), 0);
    m.block(b + Eigen::Vector3d(0.1, 0.0, 0.0));
    EXPECT_EQ(m.size(), 3u);
    EXPECT_TRUE(m.blocked(b));
    EXPECT_EQ(m.attempts(b), 1);
    EXPECT_EQ(m.numBlocked(), 3u);

    // A point belongs to the nearest anchor in range; the earlier one on a tie.
    HelixTargetMemory t(1.0, 3);
    t.note(Eigen::Vector3d(0.0, 0.0, 0.0));
    t.note(Eigen::Vector3d(1.5, 0.0, 0.0));
    ASSERT_EQ(t.size(), 2u);
    t.note(Eigen::Vector3d(0.9, 0.0, 0.0));   // 0.9 and 0.6 away: the second
    EXPECT_EQ(t.entries()[0].attempts, 1);
    EXPECT_EQ(t.entries()[1].attempts, 2);
    t.note(Eigen::Vector3d(0.75, 0.0, 0.0));  // a tie: the first
    EXPECT_EQ(t.entries()[0].attempts, 2);
    EXPECT_EQ(t.entries()[1].attempts, 2);
    EXPECT_EQ(t.attempts(Eigen::Vector3d(0.75, 0.0, 0.0)), 2);
    EXPECT_FALSE(t.blocked(Eigen::Vector3d(0.75, 0.0, 0.0)));
    t.note(Eigen::Vector3d(1.5, 0.0, 0.0));
    EXPECT_TRUE(t.blocked(Eigen::Vector3d(0.75, 0.0, 0.0)));   // in range of a blocked anchor
    EXPECT_FALSE(t.blocked(Eigen::Vector3d(-0.2, 0.0, 0.0)));  // only the unblocked one in range

    // configure() keeps the targets: more attempts allowed unblocks a target
    // that was blocked by attempts, never one that was refused.
    m.configure(0.5, 3);
    EXPECT_FALSE(m.blocked(a));
    EXPECT_TRUE(m.blocked(c));
    EXPECT_TRUE(m.blocked(b));
    EXPECT_EQ(m.note(a), 3);
    EXPECT_TRUE(m.blocked(a));

    // Non-finite points are ignored.
    const Eigen::Vector3d bad(kNaN, 0.0, 0.0);
    EXPECT_EQ(m.note(bad), 0);
    m.block(bad);
    EXPECT_EQ(m.size(), 3u);
    EXPECT_FALSE(m.blocked(bad));
    EXPECT_EQ(m.attempts(bad), 0);

    // reset() forgets everything.
    m.reset();
    EXPECT_EQ(m.size(), 0u);
    EXPECT_FALSE(m.blocked(a));
    EXPECT_FALSE(m.blocked(c));

    // Off: nothing is remembered, nothing is blocked.
    HelixTargetMemory off(0.5, 0);
    EXPECT_FALSE(off.enabled());
    EXPECT_EQ(off.note(a), 0);
    off.block(a);
    EXPECT_EQ(off.size(), 0u);
    EXPECT_FALSE(off.blocked(a));
    EXPECT_EQ(off.numBlocked(), 0u);
    EXPECT_FALSE(HelixTargetMemory(0.5, -3).enabled());

    // Deterministic: the same calls give the same memory.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-3.0, 3.0);
    HelixTargetMemory x(0.5, 2), y(0.5, 2);
    for (int i = 0; i < 200; ++i) {
        const Eigen::Vector3d p(u(rng), u(rng), 1.0);
        if (i % 7 == 0) {
            x.block(p);
            y.block(p);
        } else {
            EXPECT_EQ(x.note(p), y.note(p));
        }
    }
    ASSERT_EQ(x.size(), y.size());
    EXPECT_GT(x.numBlocked(), 0u);
    EXPECT_EQ(x.numBlocked(), y.numBlocked());
    for (size_t i = 0; i < x.size(); ++i) {
        EXPECT_TRUE(x.entries()[i].position == y.entries()[i].position);
        EXPECT_EQ(x.entries()[i].attempts, y.entries()[i].attempts);
        EXPECT_EQ(x.entries()[i].refused, y.entries()[i].refused);
        // Anchors keep their distance: no anchor lies within the radius of an earlier one.
        for (size_t j = 0; j < i; ++j) {
            EXPECT_GT((x.entries()[i].position - x.entries()[j].position).norm(), 0.5);
        }
    }
}

TEST(HelixPlannerTargetMemory, BlockedClustersAreSkipped) {
    const Scene s(true, true);  // a door (P4) and an uncertain patch (P3)
    HelixPlanner planner(openConfig());
    HelixPlanStats stats;
    const auto first = planner.plan(s.view, &s.occ, s.robot, {}, 0.0, &stats);
    const auto p3 = ofType(first, Type::SEMANTIC_UNCERTAINTY);
    const auto p4 = ofType(first, Type::FRONTIER);
    ASSERT_EQ(p3.size(), 1u);
    ASSERT_GE(p4.size(), 1u);
    EXPECT_EQ(stats.num_vacuity_clusters_blocked, 0u);
    EXPECT_EQ(stats.num_frontier_clusters_blocked, 0u);
    EXPECT_EQ(planner.targetMemory().size(), 0u);
    // Every frontier cluster of the scene, before the max_clusters cut.
    HelixPlannerConfig uncut = openConfig();
    uncut.max_clusters = 0;
    const size_t all_frontier_clusters =
        HelixPlanner(uncut).clusterFrontiers(s.view, &s.occ, kRobotZ).size();
    EXPECT_EQ(stats.num_frontier_clusters, std::min<size_t>(15, all_frontier_clusters));

    // Rule 1: the robot reached the goal of the patch. One attempt changes
    // nothing; the second blocks the target and its cluster is skipped.
    planner.noteGoalAttempt(p3[0]);
    EXPECT_EQ(planner.targetMemory().attempts(p3[0].target), 1);
    EXPECT_TRUE(sameList(planner.plan(s.view, &s.occ, s.robot, {}, 2.0, &stats), first));
    EXPECT_EQ(stats.num_vacuity_clusters_blocked, 0u);
    planner.noteGoalAttempt(p3[0]);
    EXPECT_TRUE(planner.targetMemory().blocked(p3[0].target));
    const auto third = planner.plan(s.view, &s.occ, s.robot, {}, 4.0, &stats);
    expectConsistentStats(stats, third.size());
    EXPECT_EQ(countType(third, Type::SEMANTIC_UNCERTAINTY), 0u);
    EXPECT_EQ(stats.num_vacuity_clusters, 0u);
    EXPECT_EQ(stats.num_vacuity_clusters_blocked, 1u);
    EXPECT_EQ(stats.num_high_vacuity_cells, 4u);  // the seeds are still there
    EXPECT_EQ(stats.tier(Type::SEMANTIC_UNCERTAINTY).generated, 0);
    EXPECT_TRUE(sameList(ofType(third, Type::FRONTIER), p4));  // the other tier is untouched
    EXPECT_EQ(stats.num_frontier_clusters_blocked, 0u);

    // preview() reads the memory and leaves it alone.
    const HelixPlanner& view_only = planner;
    EXPECT_TRUE(sameList(view_only.preview(s.view, &s.occ, s.robot, {}, 4.0), third));
    EXPECT_EQ(planner.targetMemory().size(), 1u);

    // Rule 2: a goal that cannot be reached blocks its target at once.
    planner.blockGoalTarget(p4[0]);
    EXPECT_TRUE(planner.targetMemory().blocked(p4[0].target));
    EXPECT_EQ(planner.targetMemory().attempts(p4[0].target), 0);
    const auto fourth = planner.plan(s.view, &s.occ, s.robot, {}, 6.0, &stats);
    EXPECT_GE(stats.num_frontier_clusters_blocked, 1u);
    // The blocked clusters are dropped before the cut to 15 clusters.
    EXPECT_EQ(stats.num_frontier_clusters,
              std::min<size_t>(15, all_frontier_clusters - stats.num_frontier_clusters_blocked));
    EXPECT_EQ(static_cast<size_t>(stats.tier(Type::FRONTIER).generated),
              24 * stats.num_frontier_clusters);
    for (const auto& g : fourth) {
        EXPECT_GT((g.target - p4[0].target).norm(), 0.5);
        EXPECT_FALSE(planner.targetMemory().blocked(g.target));
    }
    EXPECT_EQ(countType(fourth, Type::SEMANTIC_UNCERTAINTY), 0u);

    // P1 and P2 targets are never remembered.
    const size_t remembered = planner.targetMemory().size();
    for (Type type : {Type::LOOP_CLOSURE, Type::OBJECT_REOBSERVATION}) {
        HelixCandidate landmark_goal;
        landmark_goal.type = type;
        landmark_goal.target = Eigen::Vector3d(0.0, 1.0, 1.0);
        landmark_goal.target_landmark_id = 4;
        for (int i = 0; i < 3; ++i) {
            planner.noteGoalAttempt(landmark_goal);
        }
        planner.blockGoalTarget(landmark_goal);
    }
    EXPECT_EQ(planner.targetMemory().size(), remembered);
    EXPECT_FALSE(planner.targetMemory().blocked(Eigen::Vector3d(0.0, 1.0, 1.0)));

    // setConfig() keeps the memory and applies its two parameters.
    HelixPlannerConfig config = planner.config();
    config.max_goals = 3;
    planner.setConfig(config);
    EXPECT_EQ(planner.targetMemory().size(), remembered);
    EXPECT_TRUE(planner.targetMemory().blocked(p3[0].target));
    config.max_goals = 0;
    config.target_max_attempts = 3;  // two attempts are no longer enough
    planner.setConfig(config);
    EXPECT_EQ(planner.targetMemory().maxAttempts(), 3);
    EXPECT_FALSE(planner.targetMemory().blocked(p3[0].target));
    EXPECT_TRUE(planner.targetMemory().blocked(p4[0].target));  // refused stays refused
    EXPECT_EQ(countType(planner.plan(s.view, &s.occ, s.robot, {}, 8.0), Type::SEMANTIC_UNCERTAINTY),
              1u);

    // reset() forgets the targets.
    planner.setConfig(openConfig());
    planner.reset();
    EXPECT_EQ(planner.targetMemory().size(), 0u);
    EXPECT_TRUE(sameList(planner.plan(s.view, &s.occ, s.robot, {}, 0.0, &stats), first));

    // Off (target_max_attempts 0): nothing is remembered or skipped.
    HelixPlannerConfig off = openConfig();
    off.target_max_attempts = 0;
    HelixPlanner forgetful(off);
    for (const auto& g : first) {
        for (int i = 0; i < 5; ++i) {
            forgetful.noteGoalAttempt(g);
        }
        forgetful.blockGoalTarget(g);
    }
    EXPECT_EQ(forgetful.targetMemory().size(), 0u);
    EXPECT_TRUE(sameList(forgetful.plan(s.view, &s.occ, s.robot, {}, 0.0, &stats), first));
    EXPECT_EQ(stats.num_vacuity_clusters_blocked + stats.num_frontier_clusters_blocked, 0u);
}

// A blocked cluster does not use up a max_clusters slot: the cut comes after
// the blocked clusters are dropped, so the next cluster takes its place.
TEST(HelixPlannerTargetMemory, TheClusterCutComesAfterTheBlockedOnesAreDropped) {
    HelixMapView view(0.1);
    const auto putCoarse = [&](int cx, int cy, float vacuity) {
        view.upsert(view.centerOf(key(4 * cx, 4 * cy, 0)), makeCell(0, vacuity, 0));
    };
    // Three clusters far apart: A (3 coarse cells), B (2), C (2).
    putCoarse(0, 0, 0.9f);
    putCoarse(1, 0, 0.9f);
    putCoarse(0, 1, 0.9f);
    putCoarse(20, 0, 0.8f);
    putCoarse(21, 0, 0.8f);
    putCoarse(40, 0, 0.7f);
    putCoarse(41, 0, 0.7f);
    view.finalize();

    HelixPlannerConfig config = openConfig();
    config.max_clusters = 2;
    const HelixPlanner planner(config);
    const auto all = HelixPlanner(openConfig()).clusterVacuity(view);
    ASSERT_EQ(all.size(), 3u);
    ASSERT_EQ(all[0].members.size(), 3u);
    const auto two = planner.clusterVacuity(view);
    ASSERT_EQ(two.size(), 2u);
    EXPECT_TRUE(two[0].centroid == all[0].centroid);
    EXPECT_TRUE(two[1].centroid == all[1].centroid);

    HelixTargetMemory memory(0.5, 1);
    memory.note(all[0].centroid);  // A is blocked after one attempt
    size_t blocked = 99;
    size_t seeds = 0;
    const auto kept = planner.clusterVacuity(view, &seeds, &memory, &blocked);
    EXPECT_EQ(seeds, 7u);
    EXPECT_EQ(blocked, 1u);
    ASSERT_EQ(kept.size(), 2u);  // B and C: C moved up
    EXPECT_TRUE(kept[0].centroid == all[1].centroid);
    EXPECT_TRUE(kept[1].centroid == all[2].centroid);
    EXPECT_EQ(kept[1].mean_vacuity, all[2].mean_vacuity);

    // keepUnblocked itself: order kept, count reported, no memory = plain cut.
    size_t none = 99;
    const auto plain = HelixPlanner::keepUnblocked(all, nullptr, 2, &none);
    EXPECT_EQ(none, 0u);
    ASSERT_EQ(plain.size(), 2u);
    EXPECT_TRUE(plain[0].centroid == all[0].centroid);
    const HelixTargetMemory off(0.5, 0);
    EXPECT_EQ(HelixPlanner::keepUnblocked(all, &off, 0, &none).size(), 3u);
    EXPECT_EQ(none, 0u);
    memory.block(all[2].centroid);
    const auto middle = HelixPlanner::keepUnblocked(all, &memory, 0, &blocked);
    EXPECT_EQ(blocked, 2u);
    ASSERT_EQ(middle.size(), 1u);
    EXPECT_TRUE(middle[0].centroid == all[1].centroid);

    // The same for frontier clusters, through the public entry point.
    const Scene s(true);
    HelixPlannerConfig one = openConfig();
    one.max_clusters = 1;
    const HelixPlanner cut(one);
    const auto frontiers = HelixPlanner(openConfig()).clusterFrontiers(s.view, &s.occ, kRobotZ);
    ASSERT_GE(frontiers.size(), 1u);
    HelixTargetMemory refuse(0.5, 2);
    refuse.block(frontiers[0].centroid);
    size_t num_cells = 0;
    bool legacy = true;
    const auto next = cut.clusterFrontiers(s.view, &s.occ, kRobotZ, &num_cells, &legacy, &refuse,
                                           &blocked);
    EXPECT_FALSE(legacy);
    EXPECT_GT(num_cells, 0u);
    EXPECT_GE(blocked, 1u);
    for (const auto& c : next) {
        EXPECT_GT((c.centroid - frontiers[0].centroid).norm(), 0.5);
    }
    EXPECT_EQ(next.size(), std::min<size_t>(1, frontiers.size() - blocked));
}

// =============================================================================
// Repeat discount in the tier-3 seeds
// =============================================================================

TEST(HelixPlannerP3, SeedsUseTheRepeatDiscountedVacuity) {
    // Coarse aggregation: mean of vacuity x decay^num_obs over the fine cells.
    HelixMapView view(0.1);
    const auto put = [&](int x, int y, int z, float vacuity, int num_obs) {
        HelixCell cell = makeCell(0, vacuity, 0);
        cell.num_obs = static_cast<uint16_t>(num_obs);
        view.upsert(view.centerOf(key(x, y, z)), cell);
    };
    put(0, 0, 0, 0.5f, 0);   // rho 1
    put(3, 3, 3, 0.25f, 2);  // rho 0.25
    put(4, 0, 0, 1.0f, 3);   // rho 0.125
    view.finalize();
    const auto discounted = HelixPlanner::coarseCells(view, 4, 0.5);
    ASSERT_EQ(discounted.size(), 2u);
    EXPECT_DOUBLE_EQ(discounted[0].vacuity, 0.5 * (0.5 + 0.25 * 0.25));
    EXPECT_DOUBLE_EQ(discounted[1].vacuity, 0.125);
    EXPECT_EQ(discounted[0].num_cells, 2);
    // Decay 1 (and the default argument) is the plain mean, bit for bit.
    const auto plain = HelixPlanner::coarseCells(view, 4);
    const auto unit = HelixPlanner::coarseCells(view, 4, 1.0);
    ASSERT_EQ(plain.size(), 2u);
    EXPECT_DOUBLE_EQ(plain[0].vacuity, 0.375);
    EXPECT_DOUBLE_EQ(plain[1].vacuity, 1.0);
    for (size_t i = 0; i < plain.size(); ++i) {
        EXPECT_EQ(plain[i].vacuity, unit[i].vacuity);
    }

    // The west patch (vacuity 0.9, tau 0.25, decay 0.7) is a seed while
    // 0.9 x 0.7^n > 0.25, that is up to n = 3 frames.
    const auto patchSeenTimes = [](int n) {
        auto cells = shellCells(false);
        addWestPatch(cells, 0.9f);
        for (auto& entry : cells) {
            const HelixVoxelKey& k = entry.first;
            if (k.x == -21 && k.y >= -4 && k.y <= 3 && k.z >= 8 && k.z <= 15) {
                entry.second.num_obs = static_cast<uint16_t>(n);
            }
        }
        Scene scene(false);
        scene.view.clear();
        fill(scene.view, cells);
        return scene;
    };
    for (int n = 0; n <= 6; ++n) {
        const Scene s = patchSeenTimes(n);
        HelixPlanner planner(openConfig());
        HelixPlanStats stats;
        const auto goals = planner.plan(s.view, &s.occ, s.robot, {}, 0.0, &stats);
        const double expected = static_cast<double>(0.9f) * std::pow(0.7, n);
        if (n <= 3) {
            ASSERT_EQ(goals.size(), 1u) << "n = " << n;
            EXPECT_EQ(goals[0].type, Type::SEMANTIC_UNCERTAINTY);
            EXPECT_NEAR(goals[0].target_vacuity, expected, 1e-9) << "n = " << n;
            EXPECT_EQ(stats.num_high_vacuity_cells, 4u);
        } else {
            EXPECT_TRUE(goals.empty()) << "n = " << n;
            EXPECT_EQ(stats.num_high_vacuity_cells, 0u) << "n = " << n;
        }
        // The map's own vacuity statistics are not discounted.
        EXPECT_NEAR(stats.mean_cell_vacuity, stats.total_map_vacuity / s.view.size(), 1e-12);

        // Decay 1: the patch stays a seed however often it was seen.
        HelixPlannerConfig config = openConfig();
        config.utility.repeat_decay = 1.0;
        const auto undiscounted =
            HelixPlanner(config).plan(s.view, &s.occ, s.robot, {}, 0.0, &stats);
        ASSERT_EQ(undiscounted.size(), 1u);
        EXPECT_NEAR(undiscounted[0].target_vacuity, 0.9, 1e-6);
    }
    // A goal for a patch seen more often scores lower (IG, SN and TR shrink).
    HelixPlanner planner(openConfig());
    const Scene fresh = patchSeenTimes(0);
    const Scene seen = patchSeenTimes(2);
    const auto a = planner.plan(fresh.view, &fresh.occ, fresh.robot, {}, 0.0);
    const auto b = planner.plan(seen.view, &seen.occ, seen.robot, {}, 0.0);
    ASSERT_EQ(a.size(), 1u);
    ASSERT_EQ(b.size(), 1u);
    EXPECT_LT(b[0].terms.ig, a[0].terms.ig);
    EXPECT_LT(b[0].score, a[0].score);
}

// =============================================================================
// The old-behaviour switch
// =============================================================================

// repeat_decay 1, ig_counts_unknown false, min_goal_dist 0, one frontier
// radius 0.7 and target_max_attempts 0: the planner as it was before.
TEST(HelixPlannerCycle, LegacyConfigIsThePlannerBeforeTheHoverFixes) {
    const Scene plain = fullScene();
    Scene counted = fullScene();
    {
        // The same cells with observation counts: they must not be read.
        std::vector<std::pair<HelixVoxelKey, HelixCell>> cells(counted.view.cells().begin(),
                                                               counted.view.cells().end());
        int i = 0;
        for (auto& entry : cells) {
            entry.second.num_obs = static_cast<uint16_t>(1 + (i++ % 12));
        }
        counted.view.clear();
        fill(counted.view, cells);
    }

    HelixPlanner a(legacyConfig()), b(legacyConfig()), fresh(legacyConfig());
    HelixPlanStats stats_a, stats_b;
    const auto ga = a.plan(plain.view, &plain.occ, plain.robot, plain.landmarks, 0.0, &stats_a);
    const auto gb = b.plan(counted.view, &counted.occ, counted.robot, counted.landmarks, 0.0,
                           &stats_b);
    ASSERT_GE(ga.size(), 4u);
    EXPECT_TRUE(sameList(ga, gb));
    for (int t = 0; t < kHelixNumGoalTypes; ++t) {
        EXPECT_EQ(stats_b.tiers[t].rejected_at_robot, 0);
        EXPECT_EQ(stats_a.tiers[t].generated, stats_b.tiers[t].generated);
        EXPECT_EQ(stats_a.tiers[t].valid, stats_b.tiers[t].valid);
    }
    EXPECT_EQ(stats_b.num_vacuity_clusters_blocked + stats_b.num_frontier_clusters_blocked, 0u);
    // One frontier radius: 8 samples per cluster.
    EXPECT_EQ(static_cast<size_t>(stats_b.tier(Type::FRONTIER).generated),
              8 * stats_b.num_frontier_clusters);
    for (const auto& g : ofType(gb, Type::FRONTIER)) {
        EXPECT_NEAR(horizontalDistance(g.pose.translation(), g.target), 0.7 * 4.5, 1e-9);
    }

    // The target memory is off: the same goals again, whatever is noted.
    for (const auto& g : ga) {
        for (int i = 0; i < 3; ++i) {
            a.noteGoalAttempt(g);
        }
        a.blockGoalTarget(g);
    }
    EXPECT_EQ(a.targetMemory().size(), 0u);
    fresh.plan(plain.view, &plain.occ, plain.robot, plain.landmarks, 0.0);
    EXPECT_TRUE(sameList(a.plan(plain.view, &plain.occ, plain.robot, plain.landmarks, 2.0),
                         fresh.plan(plain.view, &plain.occ, plain.robot, plain.landmarks, 2.0)));

    // No no-op filter: the robot's own pose is scored like any other.
    HelixCandidate here;
    here.pose = plain.robot;
    here.type = Type::SEMANTIC_UNCERTAINTY;
    HelixReject why = HelixReject::AT_ROBOT;
    EXPECT_TRUE(a.scoreCandidate(plain.view, &plain.occ, plain.robot, here, &why));
    EXPECT_EQ(why, HelixReject::NONE);

    // The clusters are the greedy clusters cut to max_clusters, as before.
    HelixPlannerConfig small = legacyConfig();
    small.max_clusters = 1;
    const HelixPlanner cut(small);
    const std::vector<Eigen::Vector3d> frontier_cells =
        counted.occ.frontierVoxels(kRobotZ - 0.3, kRobotZ + 0.3);
    for (int max_clusters : {1, 15}) {
        small.max_clusters = max_clusters;
        const HelixPlanner planner(small);
        const auto expected = HelixPlanner::greedyCluster(frontier_cells, {}, 0.5, 5, max_clusters);
        const auto got = planner.clusterFrontiers(counted.view, &counted.occ, kRobotZ);
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_TRUE(got[i].centroid == expected[i].centroid);
            EXPECT_TRUE(got[i].seed == expected[i].seed);
            EXPECT_EQ(got[i].members.size(), expected[i].members.size());
        }
        // Seeds from the undiscounted coarse level, descending vacuity then key.
        std::vector<HelixCoarseCell> seeds;
        for (const auto& cell : HelixPlanner::coarseCells(counted.view, 4)) {
            if (cell.vacuity > 0.25) {
                seeds.push_back(cell);
            }
        }
        std::sort(seeds.begin(), seeds.end(),
                  [](const HelixCoarseCell& x, const HelixCoarseCell& y) {
                      if (x.vacuity != y.vacuity) return x.vacuity > y.vacuity;
                      return x.key < y.key;
                  });
        std::vector<Eigen::Vector3d> points;
        std::vector<double> weights;
        for (const auto& cell : seeds) {
            points.push_back(cell.center);
            weights.push_back(cell.vacuity);
        }
        const auto expected_p3 = HelixPlanner::greedyCluster(points, weights, 0.8, 2, max_clusters);
        size_t num_seeds = 0;
        const auto got_p3 = planner.clusterVacuity(counted.view, &num_seeds);
        EXPECT_EQ(num_seeds, seeds.size());
        ASSERT_EQ(got_p3.size(), expected_p3.size());
        for (size_t i = 0; i < got_p3.size(); ++i) {
            EXPECT_TRUE(got_p3[i].centroid == expected_p3[i].centroid);
            EXPECT_EQ(got_p3[i].mean_vacuity, expected_p3[i].mean_vacuity);
        }
    }

    // The defaults differ from it on the counted map.
    HelixPlanner modern(openConfig());
    EXPECT_FALSE(sameList(
        modern.plan(counted.view, &counted.occ, counted.robot, counted.landmarks, 0.0), gb));
}

// =============================================================================

// =============================================================================
// Time-budget extensions: viewpoint lattice, gain per second, unknown-space
// memory
// =============================================================================

HelixPlannerConfig latticeConfig() {
    HelixPlannerConfig c = openConfig();
    c.enable_p1 = false;
    c.enable_p2 = false;
    c.enable_lattice = true;
    c.lattice_spacing = 0.5;
    c.lattice_yaws = 8;
    c.lattice_refine = 30;
    return c;
}

TEST(HelixPlannerLattice, OffByDefaultAndGoalsStandOnTheFreeGrid) {
    EXPECT_FALSE(HelixPlannerConfig().enable_lattice);
    EXPECT_FALSE(HelixPlannerConfig().rate_utility);
    EXPECT_DOUBLE_EQ(HelixPlannerConfig().unknown_decay, 1.0);

    const Scene s = fullScene();
    HelixPlanner planner(latticeConfig());
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    EXPECT_TRUE(stats.lattice_used);
    EXPECT_GT(stats.num_lattice_positions, 4u);
    ASSERT_FALSE(goals.empty());
    EXPECT_LE(goals.size(), 30u);
    const int step = static_cast<int>(std::lround(0.5 / s.occ.config().resolution));
    for (size_t i = 0; i < goals.size(); ++i) {
        const auto& g = goals[i];
        EXPECT_TRUE(g.lattice);
        const HelixVoxelKey k = s.occ.keyOf(g.pose.translation());
        EXPECT_EQ(((k.x % step) + step) % step, 0);
        EXPECT_EQ(((k.y % step) + step) % step, 0);
        EXPECT_DOUBLE_EQ(g.pose.translation().z(), kRobotZ);
        EXPECT_TRUE(planner.utility().viewpointValid(s.view, &s.occ, g.pose.translation()));
        EXPECT_DOUBLE_EQ(g.score, planner.rankScore(g));
        // A goal is named after the larger part of its gain.
        const double unknown = g.terms.ig_unknown;
        const double hit = g.terms.ig - g.terms.ig_unknown;
        EXPECT_EQ(g.type, unknown >= hit ? Type::FRONTIER : Type::SEMANTIC_UNCERTAINTY);
        if (i > 0) {
            EXPECT_GE(goals[i - 1].score, g.score);
        }
    }
    // Twice the same call gives the same list.
    HelixPlanner again(latticeConfig());
    EXPECT_TRUE(sameList(goals, again.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));

    // Without a free-space layer the rings are used.
    HelixPlanStats legacy;
    planner.plan(s.view, nullptr, s.robot, s.landmarks, 1.0, &legacy);
    EXPECT_FALSE(legacy.lattice_used);
}

TEST(HelixPlannerLattice, ATierSwitchedOffLeavesItsPartOfTheGainOut) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.enable_p3 = false;  // frontier part only
    HelixPlanner frontier_only(config);
    const auto f = frontier_only.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_FALSE(f.empty());
    const HelixWeights& w = config.utility.weights;
    for (const auto& g : f) {
        EXPECT_EQ(g.type, Type::FRONTIER);
        EXPECT_NEAR(g.terms.total,
                    w.w_ig * g.terms.ig_unknown + w.w_sn * g.terms.sn + w.w_tr * g.terms.tr +
                        w.w_ur * g.terms.ur - w.w_mc * g.terms.mc - w.w_risk * g.terms.risk -
                        w.w_3d * g.terms.c3d,
                    1e-12);
    }
    config.enable_p3 = true;
    config.enable_p4 = false;  // semantic-uncertainty part only
    HelixPlanner uncertainty_only(config);
    for (const auto& g : uncertainty_only.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)) {
        EXPECT_EQ(g.type, Type::SEMANTIC_UNCERTAINTY);
    }
    config.enable_p3 = false;  // both off: no lattice goal
    HelixPlanner none(config);
    EXPECT_TRUE(none.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0).empty());
}

TEST(HelixPlannerLattice, RateDividesAGainByTheMotionTime) {
    const Scene s = fullScene();
    for (bool lattice : {true, false}) {
        HelixPlannerConfig config = lattice ? latticeConfig() : openConfig();
        config.rate_utility = true;
        config.utility.clock_overhead = 2.0;
        config.utility.clock_speed = 2.0;
        config.utility.clock_yaw_rate = 2.0;
        HelixPlanner planner(config);
        const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
        ASSERT_FALSE(goals.empty());
        int divided = 0;
        for (const auto& g : goals) {
            EXPECT_NEAR(g.terms.time, planner.utility().motionTime(g.pose, s.robot), 1e-12);
            EXPECT_GE(g.terms.time, 2.0);
            const double numerator = g.terms.total + planner.typeBonus(g.type);
            if (numerator > 0.0) {
                EXPECT_DOUBLE_EQ(g.score, numerator / g.terms.time);
                ++divided;
            } else {
                EXPECT_DOUBLE_EQ(g.score, numerator);
            }
        }
        EXPECT_GT(divided, 0) << "lattice " << lattice;
    }
}

TEST(HelixPlannerLattice, FramesAlongTheMoveAreUsedForTheBestCandidates) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.utility.path_frame_spacing = 0.5;
    HelixPlanner planner(config);
    HelixPlanStats stats;
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_FALSE(goals.empty());
    EXPECT_EQ(stats.num_lattice_refined, goals.size());
    bool several = false;
    for (const auto& g : goals) {
        const double length = (g.pose.translation() - s.robot.translation()).norm();
        EXPECT_EQ(g.terms.frames,
                  static_cast<int>(planner.utility().pathFrames(s.robot, g.pose).size()));
        several = several || g.terms.frames > 1;
        if (length <= 0.5) {
            EXPECT_EQ(g.terms.frames, 1);
        }
    }
    EXPECT_TRUE(several);
}

TEST(HelixPlannerLattice, RandomOrderIsABaselineOverTheSameViewpoints) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.lattice_refine = 1000;  // keep every valid viewpoint
    HelixPlanner by_gain(config);
    const auto gain = by_gain.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    config.lattice_random = true;
    HelixPlanner random(config);
    random.setLatticeSeed(7);
    const auto a = random.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_EQ(a.size(), gain.size());
    // The same viewpoints in another order, scores in [0, 1), best first.
    std::set<std::tuple<double, double, double>> set_gain, set_random;
    for (const auto& g : gain) {
        set_gain.insert(std::make_tuple(g.pose.translation().x(), g.pose.translation().y(), yawOf(g.pose)));
    }
    bool differs = false;
    for (size_t i = 0; i < a.size(); ++i) {
        set_random.insert(std::make_tuple(a[i].pose.translation().x(), a[i].pose.translation().y(), yawOf(a[i].pose)));
        EXPECT_GE(a[i].score, 0.0);
        EXPECT_LT(a[i].score, 1.0);
        if (i > 0) {
            EXPECT_GE(a[i - 1].score, a[i].score);
        }
        differs = differs || !a[i].pose.isApprox(gain[i].pose);
    }
    EXPECT_EQ(set_gain, set_random);
    EXPECT_TRUE(differs);
    // The order is a function of the seed.
    HelixPlanner again(config);
    again.setLatticeSeed(7);
    EXPECT_TRUE(sameList(a, again.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));
    again.setLatticeSeed(8);
    EXPECT_FALSE(sameList(a, again.plan(s.view, &s.occ, s.robot, s.landmarks, 1.0)));
}

TEST(HelixPlannerLattice, SampledLatticeScoresADrawOfTheSamePositions) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.lattice_refine = 1000;  // keep every valid viewpoint
    HelixPlanner all(config);
    HelixPlanStats all_stats;
    std::map<std::tuple<double, double, double>, double> score_of;
    for (const auto& g : all.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &all_stats)) {
        score_of[std::make_tuple(g.pose.translation().x(), g.pose.translation().y(), yawOf(g.pose))] = g.score;
    }
    const int n = 3;
    ASSERT_GT(all_stats.num_lattice_positions, static_cast<size_t>(n + 1));
    config.lattice_sample = n;
    HelixPlanner sampled(config);
    sampled.setLatticeSeed(7);
    HelixPlanStats stats;
    const auto a = sampled.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    // n positions of the grid and the robot's own one, scored as before.
    EXPECT_GE(stats.num_lattice_positions, static_cast<size_t>(n));
    EXPECT_LE(stats.num_lattice_positions, static_cast<size_t>(n + 1));
    ASSERT_FALSE(a.empty());
    for (const auto& g : a) {
        const auto it = score_of.find(
            std::make_tuple(g.pose.translation().x(), g.pose.translation().y(), yawOf(g.pose)));
        ASSERT_NE(it, score_of.end());
        EXPECT_EQ(g.score, it->second);
    }
    // The draw is a function of the seed, and the cache does not change it.
    HelixPlannerConfig cached_config = config;
    cached_config.lattice_cache = true;
    HelixPlanner cached(cached_config);
    cached.setLatticeSeed(7);
    EXPECT_TRUE(sameList(a, cached.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));
    bool differs = false;
    for (uint64_t seed = 8; seed < 12; ++seed) {
        cached.setLatticeSeed(seed);
        differs = differs || !sameList(a, cached.plan(s.view, &s.occ, s.robot, s.landmarks, 1.0));
    }
    EXPECT_TRUE(differs);
    // A draw larger than the lattice changes nothing.
    config.lattice_sample = 100000;
    HelixPlanner whole(config);
    HelixPlanStats whole_stats;
    whole.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &whole_stats);
    EXPECT_EQ(whole_stats.num_lattice_positions, all_stats.num_lattice_positions);
}

TEST(HelixPlannerLattice, FrontierViewsReplaceTheGridAndKeepTheScore) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.lattice_refine = 100000;  // keep every valid viewpoint
    config.max_clusters = 0;
    HelixPlanner grid(config);
    const auto on_grid = grid.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    const auto clusters = grid.clusterFrontiers(s.view, &s.occ, s.robot.translation().z());
    ASSERT_FALSE(clusters.empty());

    config.lattice_frontier_views = true;
    HelixPlanner views(config);
    HelixPlanStats stats;
    const auto a = views.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    ASSERT_FALSE(a.empty());
    const Eigen::Vector3d robot = s.robot.translation();
    std::map<double, double> grid_turns;  // yaw -> score at the robot
    for (const auto& g : on_grid) {
        if ((g.pose.translation() - robot).norm() < 1e-9) {
            grid_turns[yawOf(g.pose)] = g.score;
        }
    }
    size_t turns = 0, around = 0;
    for (const auto& g : a) {
        const Eigen::Vector3d p = g.pose.translation();
        if ((p - robot).norm() < 1e-9) {  // the robot's position is in both sets
            const auto it = grid_turns.find(yawOf(g.pose));
            ASSERT_NE(it, grid_turns.end());
            EXPECT_EQ(g.score, it->second);
            ++turns;
            continue;
        }
        bool on_circle = false;
        for (const auto& cluster : clusters) {
            const double d = (p - cluster.centroid).head<2>().norm();
            for (const double factor : config.frontier_standoff_factors) {
                on_circle = on_circle || std::fabs(d - factor * config.utility.sensor.range) < 1e-6;
            }
        }
        EXPECT_TRUE(on_circle);
        EXPECT_TRUE(s.occ.isFree(p));
        ++around;
    }
    EXPECT_EQ(turns, grid_turns.size());
    EXPECT_GT(around, 0u);
    EXPECT_GT(stats.num_lattice_positions, 1u);

    // The cache does not change the list.
    HelixPlannerConfig cached_config = config;
    cached_config.lattice_cache = true;
    HelixPlanner cached(cached_config);
    EXPECT_TRUE(sameList(a, cached.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));

    // Without a frontier the plan uses the grid.
    config.min_frontier_cluster = 1000000;
    HelixPlanner fallback(config);
    EXPECT_TRUE(sameList(on_grid, fallback.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)));
}

TEST(HelixPlannerLattice, OptimisticLatticeAndHitWeight) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.lattice_refine = 1000;
    HelixPlanner known_only(config);
    HelixPlanStats known_stats;
    const auto known = known_only.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &known_stats);
    for (const auto& g : known) {
        EXPECT_TRUE(s.occ.isFree(g.pose.translation()));
    }
    // With unknown viewpoints allowed the lattice grows into unknown space
    // (through the door), never into an occupied voxel.
    config.utility.allow_unknown_viewpoint = true;
    HelixPlanner optimistic(config);
    HelixPlanStats stats;
    const auto goals = optimistic.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0, &stats);
    EXPECT_GT(stats.num_lattice_positions, known_stats.num_lattice_positions);
    int in_unknown = 0;
    for (const auto& g : goals) {
        EXPECT_FALSE(s.occ.isOccupied(g.pose.translation()));
        in_unknown += s.occ.isUnknown(g.pose.translation()) ? 1 : 0;
    }
    EXPECT_GT(in_unknown, 0);

    // The hit weight scales the hit cells' part of the gain only.
    HelixPlannerConfig weighted = latticeConfig();
    weighted.lattice_refine = 1000;
    weighted.lattice_hit_weight = 0.25;
    HelixPlanner low(weighted);
    const HelixWeights& w = weighted.utility.weights;
    for (const auto& g : low.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0)) {
        const double hit = g.terms.ig - g.terms.ig_unknown;
        EXPECT_NEAR(g.terms.total,
                    w.w_ig * (g.terms.ig_unknown + 0.25 * hit) + w.w_sn * g.terms.sn +
                        w.w_tr * g.terms.tr + w.w_ur * g.terms.ur - w.w_mc * g.terms.mc -
                        w.w_risk * g.terms.risk - w.w_3d * g.terms.c3d,
                    1e-12);
        EXPECT_EQ(g.type, g.terms.ig_unknown >= 0.25 * hit ? Type::FRONTIER
                                                           : Type::SEMANTIC_UNCERTAINTY);
    }
}

TEST(HelixPlannerLattice, AViewpointThatWasUsedAddsLessNovelty) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.lattice_novelty = 0.2;
    HelixPlanner planner(config);
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_FALSE(goals.empty());
    const HelixCandidate top = goals.front();
    EXPECT_EQ(planner.viewpointVisits(top.pose), 0);
    // Not used yet: the full bonus is in the total.
    HelixPlannerConfig plain = config;
    plain.lattice_novelty = 0.0;
    HelixPlanner without(plain);
    const auto base = without.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    for (const auto& b : base) {
        if (b.pose.isApprox(top.pose)) {
            EXPECT_NEAR(top.terms.total, b.terms.total + 0.2, 1e-12);
        }
    }
    planner.noteGoalAttempt(top);  // the camera went there
    EXPECT_EQ(planner.viewpointVisits(top.pose), 1);
    for (const auto& g : planner.plan(s.view, &s.occ, s.robot, s.landmarks, 1.0)) {
        if (g.pose.isApprox(top.pose)) {
            EXPECT_NEAR(g.terms.total, top.terms.total - 0.1, 1e-12);  // 0.2 -> 0.1
        }
    }
    planner.reset();
    EXPECT_EQ(planner.viewpointVisits(top.pose), 0);
}

TEST(HelixPlannerLattice, UnknownSpaceThatWasLookedAtCountsLess) {
    const Scene s = fullScene();
    HelixPlannerConfig config = latticeConfig();
    config.enable_p3 = false;
    config.unknown_decay = 0.5;
    HelixPlanner planner(config);
    const auto goals = planner.plan(s.view, &s.occ, s.robot, s.landmarks, 0.0);
    ASSERT_FALSE(goals.empty());
    const HelixCandidate top = goals.front();
    ASSERT_GT(top.terms.ig_unknown, 0.0);
    ASSERT_FALSE(top.unknown_points.empty());
    EXPECT_EQ(planner.unknownMemory().size(), 0u);

    planner.noteGoalAttempt(top);  // the camera went there; the space stayed unknown
    EXPECT_GT(planner.unknownMemory().size(), 0u);
    HelixEvalOptions options;
    options.unknown_memory = &planner.unknownMemory();
    const HelixTerms after = planner.utility().evaluate(s.view, top.pose, s.robot, &s.occ, options);
    EXPECT_NEAR(after.ig_unknown, 0.5 * top.terms.ig_unknown, 1e-12);
    // A lattice goal has no target to count; a refused one blocks its position.
    EXPECT_EQ(planner.targetMemory().size(), 0u);
    planner.blockGoalTarget(top);
    EXPECT_TRUE(planner.targetMemory().blocked(top.pose.translation()));
    for (const auto& g : planner.plan(s.view, &s.occ, s.robot, s.landmarks, 1.0)) {
        EXPECT_GT((g.pose.translation() - top.pose.translation()).norm(), 0.25);
    }
    planner.reset();
    EXPECT_EQ(planner.unknownMemory().size(), 0u);
}

// =============================================================================
// Lattice cache and parallel scoring: the same goals, faster
// =============================================================================

namespace {

/// Everything a lattice goal carries, bit for bit.
bool sameLatticeGoal(const HelixCandidate& a, const HelixCandidate& b) {
    const auto samePoints = [](const std::vector<Eigen::Vector3d>& x,
                               const std::vector<Eigen::Vector3d>& y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i) {
            if (x[i] != y[i]) return false;
        }
        return true;
    };
    bool same_paths = a.path_poses.size() == b.path_poses.size();
    for (size_t i = 0; same_paths && i < a.path_poses.size(); ++i) {
        same_paths = a.path_poses[i].matrix() == b.path_poses[i].matrix();
    }
    return sameCandidate(a, b) && a.terms.ig_unknown == b.terms.ig_unknown &&
           a.terms.time == b.terms.time && a.terms.frames == b.terms.frames &&
           a.group == b.group && a.lattice == b.lattice && a.preferred == b.preferred &&
           samePoints(a.unknown_points, b.unknown_points) && same_paths;
}

::testing::AssertionResult sameGoals(const std::vector<HelixCandidate>& a,
                                     const std::vector<HelixCandidate>& b) {
    if (a.size() != b.size()) {
        return ::testing::AssertionFailure() << "sizes " << a.size() << " vs " << b.size();
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!sameLatticeGoal(a[i], b[i])) {
            return ::testing::AssertionFailure()
                   << "goal " << i << ": score " << a[i].score << " vs " << b[i].score
                   << ", ig " << a[i].terms.ig << " vs " << b[i].terms.ig << ", sn "
                   << a[i].terms.sn << " vs " << b[i].terms.sn;
        }
    }
    return ::testing::AssertionSuccess();
}

/// The counters a cycle log carries (the cache counters and timings excepted).
::testing::AssertionResult sameStats(const HelixPlanStats& a, const HelixPlanStats& b) {
    for (size_t t = 0; t < a.tiers.size(); ++t) {
        const HelixTierStats& x = a.tiers[t];
        const HelixTierStats& y = b.tiers[t];
        if (x.generated != y.generated || x.valid != y.valid ||
            x.rejected_invalid != y.rejected_invalid || x.rejected_risk != y.rejected_risk ||
            x.rejected_nonfinite != y.rejected_nonfinite ||
            x.rejected_at_robot != y.rejected_at_robot || x.proposed != y.proposed ||
            x.rejected_duplicate != y.rejected_duplicate || x.returned != y.returned) {
            return ::testing::AssertionFailure() << "tier " << t;
        }
    }
    if (a.num_lattice_positions != b.num_lattice_positions ||
        a.num_lattice_blocked != b.num_lattice_blocked ||
        a.num_lattice_refined != b.num_lattice_refined || a.lattice_used != b.lattice_used) {
        return ::testing::AssertionFailure() << "lattice counters";
    }
    return ::testing::AssertionSuccess();
}

/// A 16 m x 4 m hall, x in [-8, 8], y in [-2, 2], z in [0, 2.4], carved from
/// five points along its axis, with its shell in the map view (0.1 m). A door
/// in the east wall (|y| < 0.6, z < 2) opens to unknown space.
struct Hall {
    HelixMapView view{0.1};
    HelixOccupancy occ;
    Eigen::Isometry3d robot = poseAt(0.05, 0.05, kRobotZ);

    Hall() {
        const double hx = 8.0, hy = 2.0, height = 2.4, skin = 1e-3, spacing = 0.1;
        std::vector<Eigen::Vector3d> hits;
        for (double u = -hx + 0.5 * spacing; u < hx; u += spacing) {
            for (double z = 0.5 * spacing; z < height; z += spacing) {
                hits.emplace_back(u, hy + skin, z);
                hits.emplace_back(u, -hy - skin, z);
            }
            for (double v = -hy + 0.5 * spacing; v < hy; v += spacing) {
                hits.emplace_back(u, v, -skin);
                hits.emplace_back(u, v, height + skin);
            }
        }
        for (double v = -hy + 0.5 * spacing; v < hy; v += spacing) {
            for (double z = 0.5 * spacing; z < height; z += spacing) {
                if (!(std::fabs(v) < 0.6 && z < 2.0)) {
                    hits.emplace_back(hx + skin, v, z);  // east wall, but the door
                }
                hits.emplace_back(-hx - skin, v, z);
            }
        }
        for (double x : {-6.0, -3.0, 0.0, 3.0, 6.0}) {
            occ.integrateScan(Eigen::Vector3d(x + 0.05, 0.05, kRobotZ), hits, {}, 4.5);
        }
        std::vector<std::pair<HelixVoxelKey, HelixCell>> cells;
        const HelixCell wall = makeCell(0, 0.3f, 100);
        const HelixCell floor = makeCell(1, 0.2f, 0);
        for (int a = -80; a <= 79; ++a) {
            for (int iz = 0; iz <= 23; ++iz) {
                cells.emplace_back(key(a, 20, iz), wall);
                cells.emplace_back(key(a, -21, iz), wall);
            }
            for (int b = -20; b <= 19; ++b) {
                cells.emplace_back(key(a, b, -1), floor);
            }
        }
        for (int b = -20; b <= 19; ++b) {
            for (int iz = 0; iz <= 23; ++iz) {
                if (!(b >= -6 && b <= 5 && iz <= 19)) {
                    cells.emplace_back(key(80, b, iz), wall);
                }
                cells.emplace_back(key(-81, b, iz), wall);
            }
        }
        fill(view, cells);
    }
};

/// The four corner rays of a pinhole frustum (87 x 58 deg, pitched 20 deg
/// down) with the boresight at @p yaw, world frame.
std::array<Eigen::Vector3d, 4> frustumCorners(double yaw) {
    const Eigen::Matrix3d R = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(20.0 * M_PI / 180.0, Eigen::Vector3d::UnitY()))
                                  .toRotationMatrix();
    const double tw = std::tan(0.5 * 87.0 * M_PI / 180.0);
    const double th = std::tan(0.5 * 58.0 * M_PI / 180.0);
    return {{R * Eigen::Vector3d(1, tw, th).normalized(), R * Eigen::Vector3d(1, -tw, th).normalized(),
             R * Eigen::Vector3d(1, tw, -th).normalized(), R * Eigen::Vector3d(1, -tw, -th).normalized()}};
}

/// One synthetic frame: rays inside the frustum change the free-space layer
/// (returns at random ranges up to 4.5 m, some max-range rays), the map view
/// gets cells at some returns and changed cells near them, and @p changes
/// records it as the simulator would.
void applyFrame(Hall& h, std::mt19937& rng, const Eigen::Vector3d& origin, double yaw,
                HelixMapChanges& changes) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const std::array<Eigen::Vector3d, 4> corners = frustumCorners(yaw);
    std::vector<Eigen::Vector3d> hits, no_returns;
    std::vector<Eigen::Vector3d> new_cells;
    for (int i = 0; i < 60; ++i) {
        // A convex combination of the corners: inside the cone.
        Eigen::Vector4d wgt(unit(rng), unit(rng), unit(rng), unit(rng));
        wgt /= wgt.sum();
        Eigen::Vector3d d = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) d += wgt[k] * corners[k];
        d.normalize();
        if (unit(rng) < 0.2) {
            no_returns.push_back(d);
        } else {
            const Eigen::Vector3d p = origin + (0.8 + 3.7 * unit(rng)) * d;
            hits.push_back(p);
            if (unit(rng) < 0.5) new_cells.push_back(p);
        }
    }
    h.occ.integrateScan(origin, hits, no_returns, 4.5);
    HelixMapChanges::Frame frame;
    frame.origin = origin;
    frame.corners = corners;
    frame.range = 4.5;
    changes.frames.push_back(frame);
    // Map cells: new ones at returns, and existing ones within 0.4 m of them
    // updated (a mapper kernel reaches past the frustum).
    std::uniform_int_distribution<int> cls(0, 12);
    for (const Eigen::Vector3d& p : new_cells) {
        HelixCell c = makeCell(cls(rng), static_cast<float>(unit(rng)), unit(rng) < 0.3 ? 100 : 20);
        c.num_obs = static_cast<uint16_t>(1 + cls(rng));
        h.view.upsert(p, c);
        changes.map_cells.push_back(h.view.centerOf(h.view.keyOf(p)));
        const Eigen::Vector3d q = p + Eigen::Vector3d(0.4 * (unit(rng) - 0.5), 0.4, 0.0);
        if (const HelixCell* old = h.view.at(q)) {
            HelixCell changed = *old;
            changed.num_obs = static_cast<uint16_t>(changed.num_obs + 1);
            changed.vacuity = 0.5f * changed.vacuity;
            h.view.upsert(q, changed);
            changes.map_cells.push_back(h.view.centerOf(h.view.keyOf(q)));
        }
    }
    h.view.finalize();
}

HelixPlannerConfig cacheTestConfig() {
    HelixPlannerConfig c = latticeConfig();
    c.max_goals = 10;
    c.dedup_dist = 0.25;
    c.utility.sensor.num_rays = 64;
    c.utility.sensor.mount_pitch_down = 20.0 * M_PI / 180.0;
    c.rate_utility = true;
    c.utility.path_frame_period = 1.0;
    c.unknown_decay = 0.5;
    c.lattice_hit_weight = 0.15;
    c.lattice_novelty = 0.1;
    c.lattice_refine = 20;
    return c;
}

}  // namespace

TEST(HelixPlannerLatticeCache, OffByDefault) {
    EXPECT_FALSE(HelixPlannerConfig().lattice_cache);
    // Off, nothing is kept.
    const Scene s = fullScene();
    HelixPlanner planner(latticeConfig());
    planner.plan(s.view, &s.occ, s.robot, {}, 0.0);
    EXPECT_EQ(planner.latticeCacheSize(), 0u);
    EXPECT_EQ(planner.latticeCacheEpoch(), 0u);
}

TEST(HelixPlannerLatticeCache, SameGoalsAsWithoutItOverASequenceOfMapUpdates) {
    // (optimistic lattice, search prior: 0 off, 1 low space only, 2 low space and furniture)
    std::map<int, std::vector<double>> first_scores;  // per prior, the best score of each plan (not optimistic)
    for (const auto& variant : std::vector<std::pair<bool, int>>{{false, 0}, {true, 0}, {false, 1}, {false, 2}}) {
        const bool optimistic = variant.first;
        Hall h;
        HelixPlannerConfig config = cacheTestConfig();
        config.utility.allow_unknown_viewpoint = optimistic;
        config.search_beta_low = variant.second >= 1 ? 2.0 : 0.0;
        config.search_beta_hide = variant.second == 2 ? 3.0 : 0.0;
        config.search_z_low = 1.0;   // the hall's unknown space reaches below the robot
        SCOPED_TRACE("prior " + std::to_string(variant.second));
        config.lattice_free_mask = false;   // the reference reads the hash maps
        HelixPlanner plain(config);
        config.lattice_free_mask = true;
        HelixPlanner masked(config);
        config.lattice_cache = true;
        HelixPlanner cached(config);
        config.lattice_cache_check = true;  // and every reused value checked
        HelixPlanner checked(config);
        size_t num_checked = 0;
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> ux(-7.5, 7.5), uy(-1.5, 1.5), uyaw(-M_PI, M_PI);
        size_t reused = 0, computed = 0;
        for (int step = 0; step < 7; ++step) {
            // The frames of a move (none before the first plan), then a plan.
            HelixMapChanges changes;
            const int frames = step == 0 ? 0 : 1 + step % 3;
            for (int f = 0; f < frames; ++f) {
                applyFrame(h, rng, Eigen::Vector3d(ux(rng), uy(rng), kRobotZ), uyaw(rng), changes);
            }
            if (step == 4) {
                cached.markAllMapChanged();  // unknown changes: everything again
                checked.markAllMapChanged();
            } else {
                cached.noteMapChanges(changes);
                checked.noteMapChanges(changes);
            }
            HelixPlanStats a, b, c;
            const double now = static_cast<double>(step);
            const auto off = plain.plan(h.view, &h.occ, h.robot, {}, now, &a);
            const auto on = cached.plan(h.view, &h.occ, h.robot, {}, now, &b);
            const auto on_checked = checked.plan(h.view, &h.occ, h.robot, {}, now, &c);
            HelixPlanStats m;
            EXPECT_TRUE(sameGoals(off, masked.plan(h.view, &h.occ, h.robot, {}, now, &m)))
                << "free mask, step " << step;
            EXPECT_TRUE(sameStats(a, m)) << "free mask, step " << step;
            ASSERT_FALSE(off.empty());
            if (!optimistic) {
                first_scores[variant.second].push_back(off.front().score);
            }
            EXPECT_TRUE(sameGoals(off, on)) << "step " << step << " optimistic " << optimistic;
            EXPECT_TRUE(sameGoals(off, on_checked)) << "step " << step;
            EXPECT_TRUE(sameStats(a, b)) << "step " << step;
            EXPECT_EQ(c.lattice_cache_mismatches, 0u) << "step " << step;
            num_checked += c.lattice_cache_checked;
            EXPECT_EQ(b.lattice_cache_cleared, step == 0 || step == 4);
            if (step > 0 && step != 4) {
                reused += b.lattice_cache_headings_reused;
            }
            computed += b.lattice_cache_headings_computed;
            // The robot goes to the best goal: the unknown-space memory and
            // the viewpoint visits change in both planners.
            plain.noteGoalAttempt(off.front());
            masked.noteGoalAttempt(off.front());
            cached.noteGoalAttempt(on.front());
            checked.noteGoalAttempt(on.front());
            if (step == 2) {
                plain.blockGoalTarget(off.back());
                masked.blockGoalTarget(off.back());
                cached.blockGoalTarget(on.back());
                checked.blockGoalTarget(on.back());
            }
            h.robot = off.front().pose;
        }
        // The cache did work: some viewpoints were reused, some recomputed.
        EXPECT_GT(reused, 0u) << "optimistic " << optimistic;
        EXPECT_GT(computed, 0u);
        EXPECT_GT(num_checked, 0u);
    }
    // The prior is not a no-op here: each variant scores the plans differently.
    EXPECT_NE(first_scores[0], first_scores[1]);
    EXPECT_NE(first_scores[1], first_scores[2]);
}

TEST(HelixPlannerLatticeCache, AFarViewpointIsReusedANearOneIsRecomputed) {
    Hall h;
    HelixPlannerConfig config = cacheTestConfig();
    HelixPlanner plain(config);  // the same history, no cache
    config.lattice_cache = true;
    HelixPlanner planner(config);
    planner.noteMapChanges(HelixMapChanges());
    const auto first = planner.plan(h.view, &h.occ, h.robot, {}, 0.0);
    EXPECT_TRUE(sameGoals(plain.plan(h.view, &h.occ, h.robot, {}, 0.0), first));
    ASSERT_EQ(planner.latticeCacheEpoch(), 1u);
    // Lattice headings: yaw = -pi + 2 pi k / 8.
    const Eigen::Isometry3d east = poseAt(6.05, 0.05, kRobotZ, 0.0);        // looks +x
    const Eigen::Isometry3d west = poseAt(-6.95, 0.05, kRobotZ, -M_PI);     // looks -x
    const Eigen::Isometry3d west_back = poseAt(-4.95, 0.05, kRobotZ, 0.0);  // near, looks away
    ASSERT_EQ(planner.latticeCacheComputedAt(east), 1u);
    ASSERT_EQ(planner.latticeCacheComputedAt(west), 1u);
    ASSERT_EQ(planner.latticeCacheComputedAt(west_back), 1u);

    // A frame at the west end that looks at the west wall, and the cells it changed.
    std::mt19937 rng(3);
    HelixMapChanges changes;
    applyFrame(h, rng, Eigen::Vector3d(-7.45, 0.05, kRobotZ), -M_PI, changes);
    ASSERT_FALSE(changes.map_cells.empty());
    planner.noteMapChanges(changes);
    HelixPlanStats stats;
    const auto goals = planner.plan(h.view, &h.occ, h.robot, {}, 1.0, &stats);
    ASSERT_EQ(planner.latticeCacheEpoch(), 2u);
    EXPECT_FALSE(stats.lattice_cache_cleared);
    EXPECT_GT(stats.lattice_cache_dirty_cells, 0u);
    EXPECT_EQ(planner.latticeCacheComputedAt(east), 1u);  // 13 m away: reused
    EXPECT_EQ(planner.latticeCacheComputedAt(west), 2u);  // looks at the change: recomputed
    // Its sector (4.5 m towards +x from x = -4.95) stays clear of the
    // frame's (towards -x from x = -7.45) and of the cells: reused.
    EXPECT_EQ(planner.latticeCacheComputedAt(west_back), 1u);
    EXPECT_GT(stats.lattice_cache_headings_reused, 0u);
    EXPECT_GT(stats.lattice_cache_headings_computed, 0u);
    // And what it gives is what the planner without the cache gives.
    EXPECT_TRUE(sameGoals(plain.plan(h.view, &h.occ, h.robot, {}, 1.0), goals));

    // The robot went to the best goal (by the east door): the unknown-space
    // regions it looked into decay. That makes stale only what read them.
    ASSERT_FALSE(goals.empty());
    plain.noteGoalAttempt(goals.front());
    planner.noteGoalAttempt(goals.front());
    planner.noteMapChanges(HelixMapChanges());
    const auto third = planner.plan(h.view, &h.occ, h.robot, {}, 2.0, &stats);
    EXPECT_FALSE(stats.lattice_cache_cleared);
    EXPECT_EQ(planner.latticeCacheComputedAt(west), 2u);
    EXPECT_TRUE(sameGoals(plain.plan(h.view, &h.occ, h.robot, {}, 2.0), third));

    // No report before a plan: everything again.
    planner.plan(h.view, &h.occ, h.robot, {}, 3.0, &stats);
    EXPECT_TRUE(stats.lattice_cache_cleared);
    EXPECT_EQ(planner.latticeCacheComputedAt(east), planner.latticeCacheEpoch());
    // reset() and setConfig() drop it.
    planner.reset();
    EXPECT_EQ(planner.latticeCacheSize(), 0u);
    planner.noteMapChanges(HelixMapChanges());
    planner.plan(h.view, &h.occ, h.robot, {}, 0.0);
    EXPECT_GT(planner.latticeCacheSize(), 0u);
    planner.setConfig(config);
    EXPECT_EQ(planner.latticeCacheSize(), 0u);
}

// A change report the dirty grid cannot place (a frame with no finite range or
// origin, a changed cell that is not finite) drops the whole cache.
TEST(HelixPlannerLatticeCache, AReportThatCannotBePlacedDropsTheCache) {
    Hall h;
    HelixPlannerConfig config = cacheTestConfig();
    config.lattice_cache = true;
    HelixPlanner planner(config);
    planner.noteMapChanges(HelixMapChanges());
    planner.plan(h.view, &h.occ, h.robot, {}, 0.0);
    HelixPlanStats stats;
    planner.noteMapChanges(HelixMapChanges());
    planner.plan(h.view, &h.occ, h.robot, {}, 1.0, &stats);
    ASSERT_FALSE(stats.lattice_cache_cleared);  // an empty report keeps it
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int c = 0; c < 4; ++c) {
        HelixMapChanges changes;
        HelixMapChanges::Frame frame;
        frame.origin = Eigen::Vector3d(0.0, 0.0, kRobotZ);
        frame.range = 4.5;
        if (c == 0) frame.range = std::numeric_limits<double>::infinity();
        if (c == 1) frame.range = 0.0;  // the default of a Frame
        if (c == 2) frame.origin.x() = nan;
        changes.frames.push_back(frame);
        if (c == 3) changes.map_cells.push_back(Eigen::Vector3d(nan, 0.0, kRobotZ));
        planner.noteMapChanges(changes);
        planner.plan(h.view, &h.occ, h.robot, {}, 2.0 + c, &stats);
        EXPECT_TRUE(stats.lattice_cache_cleared) << "case " << c;
        // and a good report after it keeps the cache again
        planner.noteMapChanges(HelixMapChanges());
        planner.plan(h.view, &h.occ, h.robot, {}, 2.5 + c, &stats);
        EXPECT_FALSE(stats.lattice_cache_cleared) << "case " << c;
    }
}

TEST(HelixPlannerLatticeCache, AnyThreadCountGivesTheSameGoals) {
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    for (bool cache : {false, true}) {
        std::vector<std::vector<std::vector<HelixCandidate>>> runs;
        std::vector<std::vector<HelixPlanStats>> run_stats;
        for (int threads : {1, 2, 3, 8}) {
            omp_set_num_threads(threads);
            Hall h;
            HelixPlannerConfig config = cacheTestConfig();
            config.lattice_cache = cache;
            HelixPlanner planner(config);
            std::mt19937 rng(5);
            std::uniform_real_distribution<double> ux(-7.5, 7.5), uy(-1.5, 1.5), uyaw(-M_PI, M_PI);
            runs.emplace_back();
            run_stats.emplace_back();
            for (int step = 0; step < 4; ++step) {
                HelixMapChanges changes;
                for (int f = 0; step > 0 && f < 2; ++f) {
                    applyFrame(h, rng, Eigen::Vector3d(ux(rng), uy(rng), kRobotZ), uyaw(rng),
                               changes);
                }
                planner.noteMapChanges(changes);
                HelixPlanStats stats;
                runs.back().push_back(planner.plan(h.view, &h.occ, h.robot, {}, step, &stats));
                run_stats.back().push_back(stats);
                ASSERT_FALSE(runs.back().back().empty());
                planner.noteGoalAttempt(runs.back().back().front());
                h.robot = runs.back().back().front().pose;
            }
        }
        for (size_t r = 1; r < runs.size(); ++r) {
            for (size_t step = 0; step < runs[0].size(); ++step) {
                EXPECT_TRUE(sameGoals(runs[0][step], runs[r][step]))
                    << "cache " << cache << " run " << r << " step " << step;
                EXPECT_TRUE(sameStats(run_stats[0][step], run_stats[r][step]));
            }
        }
    }
    omp_set_num_threads(saved);
#else
    GTEST_SKIP() << "built without OpenMP";
#endif
}

TEST(HelixPlannerLattice, TheGainOfFramesIsTheOneOfTheGoals) {
    Hall h;
    const HelixPlannerConfig config = cacheTestConfig();
    HelixPlanner planner(config);
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> ux(-7.5, 7.5), uy(-1.5, 1.5), uyaw(-M_PI, M_PI);
    for (int step = 0; step < 3; ++step) {
        HelixMapChanges changes;
        for (int f = 0; f < 2; ++f) {
            applyFrame(h, rng, Eigen::Vector3d(ux(rng), uy(rng), kRobotZ), uyaw(rng), changes);
        }
        planner.noteMapChanges(changes);
        const std::vector<HelixCandidate> goals = planner.plan(h.view, &h.occ, h.robot, {}, step);
        ASSERT_FALSE(goals.empty());
        HelixFreeMask mask;
        mask.build(h.view, h.occ);
        for (const HelixCandidate& c : goals) {
            const std::vector<Eigen::Isometry3d> frames = planner.utility().pathFrames(h.robot, c.pose);
            const double expected = config.utility.weights.w_ig *
                                    (c.terms.ig_unknown + config.lattice_hit_weight * (c.terms.ig - c.terms.ig_unknown));
            EXPECT_DOUBLE_EQ(planner.framesGain(h.view, &h.occ, frames), expected);
            EXPECT_DOUBLE_EQ(planner.framesGain(h.view, &h.occ, frames, &mask), expected);
            // Frames that show the same again add nothing.
            std::vector<Eigen::Isometry3d> twice = frames;
            twice.insert(twice.end(), frames.begin(), frames.end());
            EXPECT_NEAR(planner.framesGain(h.view, &h.occ, twice), expected, 1e-12);
        }
        planner.noteGoalAttempt(goals.front());
        h.robot = goals.front().pose;
    }
    EXPECT_EQ(planner.framesGain(h.view, &h.occ, {}), 0.0);
}

TEST(HelixUtilitySplit, ThePartsGiveTheWholeBitForBit) {
    const Scene s = fullScene();
    HelixUtilityConfig config;
    config.repeat_decay = 0.7;
    config.path_frame_period = 1.0;
    HelixUtility u(config);
    HelixUnknownMemory memory(0.4, 0.5);
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> uxy(-1.8, 1.8), uyaw(-M_PI, M_PI);
    const std::vector<double> rho = u.repeatDiscountTable();
    const std::array<double, 256> novelty = HelixUtility::noveltyTable(s.view);
    for (int i = 0; i < 40; ++i) {
        const Eigen::Isometry3d v = poseAt(uxy(rng), uxy(rng), kRobotZ, uyaw(rng));
        const Eigen::Isometry3d robot = poseAt(uxy(rng), uxy(rng), kRobotZ, uyaw(rng));
        EXPECT_EQ(u.collisionRisk(s.view, v.translation(), robot.translation(), &s.occ),
                  HelixUtility::combineRisk(u.clearanceRisk(s.view, v.translation(), &s.occ),
                                            u.approachRisk(s.view, v.translation(),
                                                           robot.translation(), &s.occ)));
        const HelixUtility::RayStats rays = u.castRays(s.view, v, &s.occ);
        EXPECT_EQ(u.uncertaintyReduction(rays, s.view),
                  u.uncertaintyReductionFrom(u.removableVacuity(rays), s.view));
        std::vector<HelixNoveltyHit> hits;
        for (const auto& hit : rays.hits) {
            HelixNoveltyHit n;
            n.num_obs = hit.cell.num_obs;
            n.pred_class = hit.cell.pred_class;
            hits.push_back(n);
        }
        EXPECT_EQ(u.semanticNovelty(rays, s.view),
                  u.semanticNovelty(rays.num_rays, rays.num_unknown, hits, rho, novelty));
        // The frames along the move cast by the caller give the same terms.
        HelixEvalOptions options;
        options.unknown_memory = &memory;
        options.have_point_costs = true;
        options.risk = 0.25;
        options.c3d = 0.125;
        std::vector<HelixUtility::RayStats> frames;
        for (const Eigen::Isometry3d& pose : u.pathFrames(robot, v)) {
            frames.push_back(u.castRays(s.view, pose, &s.occ));
        }
        const HelixTerms a = u.evaluate(s.view, v, robot, &s.occ, options);
        const HelixTerms b = u.evaluateWithFrames(s.view, v, robot, &s.occ, options, frames);
        EXPECT_TRUE(sameTerms(a, b));
        EXPECT_EQ(a.ig_unknown, b.ig_unknown);
        EXPECT_EQ(a.frames, b.frames);
        EXPECT_EQ(a.total, u.weightedTotal(a));
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
