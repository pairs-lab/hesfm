/**
 * @file test_helix_occupancy.cpp
 * @brief Unit tests for the HELIX free-space layer: the exact voxel
 *        traversal (3D DDA) and the ray-carved log-odds grid
 *        (HelixOccupancy), on a synthetic box room.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/helix_occupancy.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace hesfm;

namespace {

using Key = HelixVoxelKey;

Key key(int x, int y, int z) {
    Key k;
    k.x = x;
    k.y = y;
    k.z = z;
    return k;
}

struct Visit {
    Key key;
    double t;
};

std::vector<Visit> traverse(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            double resolution) {
    std::vector<Visit> out;
    helixTraverseVoxels(a, b, resolution, [&](const Key& k, double t) {
        out.push_back({k, t});
        return true;
    });
    return out;
}

/**
 * Length [m] of the part of segment a->b inside voxel @p k inflated by
 * @p eps on every side (slab test). Negative when they do not meet.
 */
double overlapLength(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                     const Key& k, double resolution, double eps) {
    const Eigen::Vector3d d = b - a;
    const int idx[3] = {k.x, k.y, k.z};
    double t0 = 0.0, t1 = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double lo = idx[axis] * resolution - eps;
        const double hi = (idx[axis] + 1) * resolution + eps;
        if (std::fabs(d[axis]) < 1e-300) {
            if (a[axis] < lo || a[axis] > hi) {
                return -1.0;
            }
            continue;
        }
        double ta = (lo - a[axis]) / d[axis];
        double tb = (hi - a[axis]) / d[axis];
        if (ta > tb) {
            std::swap(ta, tb);
        }
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
    }
    return (t1 - t0) * d.norm();
}

/// Distance from x to the nearest voxel boundary along one axis.
double boundaryDistance(double x, double resolution) {
    const double q = x / resolution;
    return std::fabs(q - std::round(q)) * resolution;
}

/// Full check of one traversal against two independent references.
void checkTraversal(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                    double resolution) {
    SCOPED_TRACE(::testing::Message()
                 << "segment (" << a.transpose() << ") -> (" << b.transpose()
                 << ") res " << resolution);
    const std::vector<Visit> visits = traverse(a, b, resolution);
    const Key first = helixVoxelKeyOf(a, resolution);
    const Key last = helixVoxelKeyOf(b, resolution);
    const double length = (b - a).norm();

    // Starts and ends in the right voxels, moves one face at a time, never
    // revisits a voxel, and takes exactly the Manhattan number of steps.
    ASSERT_FALSE(visits.empty());
    EXPECT_TRUE(visits.front().key == first);
    EXPECT_TRUE(visits.back().key == last);
    const size_t manhattan = static_cast<size_t>(std::abs(last.x - first.x) +
                                                 std::abs(last.y - first.y) +
                                                 std::abs(last.z - first.z));
    EXPECT_EQ(visits.size(), manhattan + 1);

    std::set<Key> visited;
    for (size_t i = 0; i < visits.size(); ++i) {
        EXPECT_TRUE(visited.insert(visits[i].key).second) << "voxel visited twice";
        EXPECT_GE(visits[i].t, 0.0);
        EXPECT_LE(visits[i].t, length);
        if (i > 0) {
            const Key& p = visits[i - 1].key;
            const Key& q = visits[i].key;
            EXPECT_EQ(std::abs(q.x - p.x) + std::abs(q.y - p.y) + std::abs(q.z - p.z), 1);
            EXPECT_GE(visits[i].t, visits[i - 1].t);
        }
        // The entry point really lies on this voxel.
        if (length > 0.0) {
            const Eigen::Vector3d entry = a + (visits[i].t / length) * (b - a);
            EXPECT_GE(overlapLength(entry, entry, visits[i].key, resolution, 1e-9), 0.0);
        }
    }

    // Reference 1 (exact slab test over the whole bounding box): every voxel
    // whose interior the segment crosses is visited (the box is shrunk by
    // 1e-9 so a segment lying on a face belongs to one side only), and every
    // visited voxel touches the segment.
    const Key lo = key(std::min(first.x, last.x), std::min(first.y, last.y),
                       std::min(first.z, last.z));
    const Key hi = key(std::max(first.x, last.x), std::max(first.y, last.y),
                       std::max(first.z, last.z));
    size_t crossed = 0;
    for (int ix = lo.x - 1; ix <= hi.x + 1; ++ix) {
        for (int iy = lo.y - 1; iy <= hi.y + 1; ++iy) {
            for (int iz = lo.z - 1; iz <= hi.z + 1; ++iz) {
                const Key k = key(ix, iy, iz);
                if (overlapLength(a, b, k, resolution, -1e-9) > 1e-7) {
                    ++crossed;
                    EXPECT_EQ(visited.count(k), 1u)
                        << "crossed voxel not visited: " << ix << " " << iy << " " << iz;
                }
            }
        }
    }
    for (const auto& v : visits) {
        EXPECT_GE(overlapLength(a, b, v.key, resolution, 1e-9), -1e-12)
            << "visited voxel off the segment: " << v.key.x << " " << v.key.y << " "
            << v.key.z;
    }
    EXPECT_LE(crossed, visits.size());

    // Reference 2 (dense sampling): every sample lands in a visited voxel.
    const int samples = 2000;
    for (int i = 0; i <= samples; ++i) {
        const Eigen::Vector3d p = a + (static_cast<double>(i) / samples) * (b - a);
        if (boundaryDistance(p.x(), resolution) < 1e-9 ||
            boundaryDistance(p.y(), resolution) < 1e-9 ||
            boundaryDistance(p.z(), resolution) < 1e-9) {
            continue;  // on a face: either neighbour is a valid answer
        }
        EXPECT_EQ(visited.count(helixVoxelKeyOf(p, resolution)), 1u)
            << "sample " << i << " outside the traversal";
    }
}

// ── synthetic box room ──────────────────────────────────────────────────────

// Interior [-2, 2] x [-2, 2] x [0, 2.4] m. At 0.1 m the interior voxels are
// ix, iy in [-20, 19], iz in [0, 23]; the wall layers are ix = 20 / -21,
// iy = 20 / -21, iz = -1 (floor) and iz = 24 (ceiling).
const double kHalf = 2.0;
const double kHeight = 2.4;
const double kSkin = 1e-3;     // hit points sit this far inside the wall voxels
const double kSpacing = 0.05;  // sample spacing on every face
const Eigen::Vector3d kRoomCentre(0.05, 0.05, 1.25);
const double kDoorRange = 4.5;

struct Scan {
    std::vector<Eigen::Vector3d> hits;
    std::vector<Eigen::Vector3d> no_returns;
};

/// Door in the +X wall: |y| < 0.5 m, z < 2.0 m.
bool inDoor(const Eigen::Vector3d& p) {
    return p.x() > kHalf && std::fabs(p.y()) < 0.5 && p.z() < 2.0;
}

/// Depth scan of the closed room (or the room with a door) from its centre.
Scan roomScan(bool with_door) {
    Scan scan;
    const auto add = [&](const Eigen::Vector3d& p) {
        if (!(with_door && inDoor(p))) {
            scan.hits.push_back(p);
        }
    };
    if (with_door) {
        // Rays through the opening return nothing. They are sampled finer
        // than the walls (0.02 m) so that the carved cone behind the door
        // stays solid out to the carving range.
        const double fine = 0.02;
        for (int i = 0; i < 50; ++i) {
            for (int j = 0; j < 100; ++j) {
                const Eigen::Vector3d p(kHalf + kSkin, -0.5 + (i + 0.5) * fine,
                                        (j + 0.5) * fine);
                scan.no_returns.push_back(p - kRoomCentre);
            }
        }
    }
    const int n_side = static_cast<int>(std::lround(2.0 * kHalf / kSpacing));
    const int n_up = static_cast<int>(std::lround(kHeight / kSpacing));
    for (int i = 0; i < n_side; ++i) {
        const double u = -kHalf + (i + 0.5) * kSpacing;
        for (int j = 0; j < n_up; ++j) {
            const double z = (j + 0.5) * kSpacing;
            add(Eigen::Vector3d(kHalf + kSkin, u, z));
            add(Eigen::Vector3d(-kHalf - kSkin, u, z));
            add(Eigen::Vector3d(u, kHalf + kSkin, z));
            add(Eigen::Vector3d(u, -kHalf - kSkin, z));
        }
        for (int j = 0; j < n_side; ++j) {
            const double v = -kHalf + (j + 0.5) * kSpacing;
            add(Eigen::Vector3d(u, v, -kSkin));
            add(Eigen::Vector3d(u, v, kHeight + kSkin));
        }
    }
    return scan;
}

void carveRoom(HelixOccupancy& occ, bool with_door) {
    const Scan scan = roomScan(with_door);
    occ.integrateScan(kRoomCentre, scan.hits, scan.no_returns, kDoorRange);
}

/// Sorted (key, log-odds) dump: the grid content without the hash order.
std::vector<std::pair<Key, float>> dump(const HelixOccupancy& occ) {
    std::vector<std::pair<Key, float>> out(occ.voxels().begin(), occ.voxels().end());
    std::sort(out.begin(), out.end(),
              [](const std::pair<Key, float>& a, const std::pair<Key, float>& b) {
                  return a.first < b.first;
              });
    return out;
}

bool sameDump(const std::vector<std::pair<Key, float>>& a,
              const std::vector<std::pair<Key, float>>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i].first == b[i].first) || a[i].second != b[i].second) {
            return false;
        }
    }
    return true;
}

}  // namespace

// ===========================================================================
// Voxel traversal
// ===========================================================================

TEST(HelixTraversal, KeyAndCenterRoundtrip) {
    const double res = 0.1;
    EXPECT_TRUE(helixVoxelKeyOf(Eigen::Vector3d(0.05, 0.05, 0.05), res) == key(0, 0, 0));
    EXPECT_TRUE(helixVoxelKeyOf(Eigen::Vector3d(-0.05, -0.15, 1.23), res) == key(-1, -2, 12));
    const Key k = key(-7, 3, 11);
    EXPECT_TRUE(helixVoxelKeyOf(helixVoxelCenter(k, res), res) == k);
    EXPECT_NEAR(helixVoxelCenter(k, res).x(), -0.65, 1e-12);

    // Lexicographic order.
    EXPECT_TRUE(key(0, 5, 5) < key(1, 0, 0));
    EXPECT_TRUE(key(1, 0, 5) < key(1, 1, 0));
    EXPECT_TRUE(key(1, 1, 0) < key(1, 1, 1));
    EXPECT_FALSE(key(1, 1, 1) < key(1, 1, 1));
}

TEST(HelixTraversal, RandomSegmentsMatchReferences) {
    std::mt19937 rng(20261113u);
    std::uniform_real_distribution<double> coord(-3.0, 3.0);
    std::uniform_real_distribution<double> small(-0.4, 0.4);
    const double resolutions[3] = {0.1, 0.05, 0.25};

    int checked = 0;
    for (int i = 0; i < 300; ++i) {
        const Eigen::Vector3d a(coord(rng), coord(rng), coord(rng));
        // Two thirds long segments, one third short ones.
        const Eigen::Vector3d b = (i % 3 == 0)
            ? Eigen::Vector3d(a + Eigen::Vector3d(small(rng), small(rng), small(rng)))
            : Eigen::Vector3d(coord(rng), coord(rng), coord(rng));
        checkTraversal(a, b, resolutions[i % 3]);
        ++checked;
        if (::testing::Test::HasFailure()) {
            break;  // one failing segment is enough output
        }
    }
    EXPECT_EQ(checked, 300);
}

TEST(HelixTraversal, AxisAlignedSegments) {
    const double res = 0.1;
    // Along +X through 10 voxels, at a generic y, z.
    {
        const auto v = traverse(Eigen::Vector3d(0.05, 0.03, 0.07),
                                Eigen::Vector3d(0.95, 0.03, 0.07), res);
        ASSERT_EQ(v.size(), 10u);
        for (int i = 0; i < 10; ++i) {
            EXPECT_TRUE(v[i].key == key(i, 0, 0));
        }
        EXPECT_NEAR(v[1].t, 0.05, 1e-12);
        EXPECT_NEAR(v[9].t, 0.85, 1e-12);
    }
    // Along -Y and -Z into negative coordinates.
    {
        const auto v = traverse(Eigen::Vector3d(0.05, 0.25, 0.05),
                                Eigen::Vector3d(0.05, -0.35, 0.05), res);
        ASSERT_EQ(v.size(), 7u);
        for (int i = 0; i < 7; ++i) {
            EXPECT_TRUE(v[i].key == key(0, 2 - i, 0));
        }
    }
    {
        const auto v = traverse(Eigen::Vector3d(-0.25, -0.25, 0.15),
                                Eigen::Vector3d(-0.25, -0.25, -0.45), res);
        ASSERT_EQ(v.size(), 7u);
        for (int i = 0; i < 7; ++i) {
            EXPECT_TRUE(v[i].key == key(-3, -3, 1 - i));
        }
    }
    // Axis aligned, both directions, against the references.
    checkTraversal(Eigen::Vector3d(-1.23, 0.41, 0.77), Eigen::Vector3d(1.52, 0.41, 0.77), res);
    checkTraversal(Eigen::Vector3d(1.52, 0.41, 0.77), Eigen::Vector3d(-1.23, 0.41, 0.77), res);
    checkTraversal(Eigen::Vector3d(0.33, -2.0, 0.77), Eigen::Vector3d(0.33, 1.9, 0.77), res);
    checkTraversal(Eigen::Vector3d(0.33, 0.41, 1.5), Eigen::Vector3d(0.33, 0.41, -1.5), res);
    // Lying exactly on a voxel face (y = 0.5 is a boundary at 0.25 m).
    checkTraversal(Eigen::Vector3d(-0.9, 0.5, 0.1), Eigen::Vector3d(0.9, 0.5, 0.1), 0.25);
    // Exact diagonal through voxel corners.
    checkTraversal(Eigen::Vector3d(-0.5, -0.5, -0.5), Eigen::Vector3d(0.75, 0.75, 0.75), 0.25);
    checkTraversal(Eigen::Vector3d(0.75, 0.75, 0.75), Eigen::Vector3d(-0.5, -0.5, -0.5), 0.25);
}

TEST(HelixTraversal, DegenerateSegments) {
    const double res = 0.1;
    // Zero length: exactly one voxel, t = 0.
    const Eigen::Vector3d p(-0.42, 0.17, 2.03);
    const auto v = traverse(p, p, res);
    ASSERT_EQ(v.size(), 1u);
    EXPECT_TRUE(v[0].key == helixVoxelKeyOf(p, res));
    EXPECT_EQ(v[0].t, 0.0);

    // Inside one voxel: one visit.
    EXPECT_EQ(traverse(Eigen::Vector3d(0.01, 0.01, 0.01),
                       Eigen::Vector3d(0.09, 0.09, 0.09), res).size(), 1u);

    // A denormal step across a voxel face still ends in the end voxel.
    checkTraversal(Eigen::Vector3d(0.0, 0.05, 0.05), Eigen::Vector3d(-1e-320, 1.05, 0.05), res);
    checkTraversal(Eigen::Vector3d(-1e-320, 1.05, 0.05), Eigen::Vector3d(0.0, 0.05, 0.05), res);

    // Non-finite input visits nothing.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(traverse(Eigen::Vector3d(nan, 0, 0), p, res).empty());
    EXPECT_TRUE(traverse(p, Eigen::Vector3d(0, nan, 0), res).empty());

    // The visitor can stop the walk early.
    int count = 0;
    helixTraverseVoxels(Eigen::Vector3d(0.05, 0.05, 0.05), Eigen::Vector3d(2.05, 0.05, 0.05),
                        res, [&](const Key&, double) { return ++count < 4; });
    EXPECT_EQ(count, 4);
}

// ===========================================================================
// Log-odds updates
// ===========================================================================

TEST(HelixOccupancy, DefaultsAndSingleRay) {
    HelixOccupancy occ;
    EXPECT_NEAR(occ.resolution(), 0.1, 1e-12);
    EXPECT_FLOAT_EQ(occ.config().log_odds_hit, 0.85f);
    EXPECT_FLOAT_EQ(occ.config().log_odds_miss, -0.4f);
    EXPECT_FLOAT_EQ(occ.config().log_odds_min, -2.0f);
    EXPECT_FLOAT_EQ(occ.config().log_odds_max, 3.5f);
    EXPECT_FLOAT_EQ(occ.config().occupied_threshold, 0.0f);
    EXPECT_EQ(occ.size(), 0u);
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.05, 0.05, 0.05)));
    EXPECT_EQ(occ.state(key(0, 0, 0)), HelixOccState::UNKNOWN);

    // One hit ray along +X: voxels 0..4 free, voxel 5 occupied, 6 unknown.
    occ.integrateRay(Eigen::Vector3d(0.05, 0.05, 0.05), Eigen::Vector3d(0.55, 0.05, 0.05), true);
    EXPECT_EQ(occ.size(), 6u);
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(occ.isFree(key(i, 0, 0)));
        EXPECT_FLOAT_EQ(occ.logOdds(key(i, 0, 0)), -0.4f);
    }
    EXPECT_TRUE(occ.isOccupied(key(5, 0, 0)));
    EXPECT_TRUE(occ.isOccupied(Eigen::Vector3d(0.55, 0.05, 0.05)));
    EXPECT_FLOAT_EQ(occ.logOdds(key(5, 0, 0)), 0.85f);
    EXPECT_TRUE(occ.isUnknown(key(6, 0, 0)));
    EXPECT_FLOAT_EQ(occ.logOdds(key(6, 0, 0)), 0.0f);

    // A miss ray: the end voxel is carved free too.
    occ.integrateRay(Eigen::Vector3d(0.05, 0.05, 0.05), Eigen::Vector3d(0.05, 0.35, 0.05), false);
    EXPECT_TRUE(occ.isFree(key(0, 3, 0)));
    EXPECT_TRUE(occ.isUnknown(key(0, 4, 0)));

    // Three misses bring the occupied voxel back to free (0.85 - 1.2 < 0).
    for (int i = 0; i < 3; ++i) {
        occ.integrateRay(Eigen::Vector3d(0.05, 0.05, 0.05), Eigen::Vector3d(0.75, 0.05, 0.05),
                         false);
    }
    EXPECT_NEAR(occ.logOdds(key(5, 0, 0)), -0.35f, 1e-6);
    EXPECT_TRUE(occ.isFree(key(5, 0, 0)));

    occ.clear();
    EXPECT_EQ(occ.size(), 0u);
    EXPECT_TRUE(occ.isUnknown(key(0, 0, 0)));
}

TEST(HelixOccupancy, Clamping) {
    HelixOccupancy occ;
    const Eigen::Vector3d origin(0.05, 0.05, 0.05);
    const Eigen::Vector3d wall(0.55, 0.05, 0.05);
    for (int i = 0; i < 20; ++i) {
        occ.integrateRay(origin, wall, true);
    }
    EXPECT_FLOAT_EQ(occ.logOdds(key(5, 0, 0)), 3.5f);   // upper clamp
    EXPECT_FLOAT_EQ(occ.logOdds(key(2, 0, 0)), -2.0f);  // lower clamp
    EXPECT_TRUE(occ.isOccupied(key(5, 0, 0)));
    EXPECT_TRUE(occ.isFree(key(2, 0, 0)));

    // Clamped values recover in a bounded number of updates:
    // 3.5 - 14 * 0.4 = -2.1 -> clamped to -2.
    for (int i = 0; i < 14; ++i) {
        occ.integrateRay(origin, Eigen::Vector3d(0.75, 0.05, 0.05), false);
    }
    EXPECT_FLOAT_EQ(occ.logOdds(key(5, 0, 0)), -2.0f);

    // Custom threshold and resolution.
    HelixOccupancyConfig cfg;
    cfg.resolution = 0.25;
    cfg.occupied_threshold = 1.0f;
    HelixOccupancy coarse(cfg);
    coarse.integrateRay(Eigen::Vector3d(0.1, 0.1, 0.1), Eigen::Vector3d(0.6, 0.1, 0.1), true);
    EXPECT_NEAR(coarse.resolution(), 0.25, 1e-12);
    EXPECT_TRUE(coarse.isFree(key(2, 0, 0)));  // 0.85 is not above 1.0
    coarse.integrateRay(Eigen::Vector3d(0.1, 0.1, 0.1), Eigen::Vector3d(0.6, 0.1, 0.1), true);
    EXPECT_TRUE(coarse.isOccupied(key(2, 0, 0)));  // 1.7 is
}

TEST(HelixOccupancy, ScanHitPrecedenceAndSingleUpdate) {
    const Eigen::Vector3d origin(0.05, 0.05, 0.05);
    const Eigen::Vector3d near_hit(0.55, 0.05, 0.05);   // ends in voxel 5
    const Eigen::Vector3d far_hit(0.95, 0.05, 0.05);    // passes through voxel 5

    // Sequential rays: the grazing ray erodes the hit (0.85 - 0.4).
    HelixOccupancy sequential;
    sequential.integrateRay(origin, near_hit, true);
    sequential.integrateRay(origin, far_hit, true);
    EXPECT_NEAR(sequential.logOdds(key(5, 0, 0)), 0.45f, 1e-6);

    // One scan: the hit wins, whatever the order of the points.
    for (int order = 0; order < 2; ++order) {
        HelixOccupancy occ;
        const std::vector<Eigen::Vector3d> points =
            (order == 0) ? std::vector<Eigen::Vector3d>{near_hit, far_hit}
                         : std::vector<Eigen::Vector3d>{far_hit, near_hit};
        occ.integrateScan(origin, points, {}, 0.0);
        EXPECT_FLOAT_EQ(occ.logOdds(key(5, 0, 0)), 0.85f) << "order " << order;
        EXPECT_FLOAT_EQ(occ.logOdds(key(9, 0, 0)), 0.85f);
        EXPECT_TRUE(occ.isOccupied(key(5, 0, 0)));
        EXPECT_FLOAT_EQ(occ.logOdds(key(7, 0, 0)), -0.4f);
    }

    // 50 rays into one voxel in one scan: every voxel is updated once.
    {
        HelixOccupancy occ;
        std::vector<Eigen::Vector3d> points;
        for (int i = 0; i < 50; ++i) {
            points.emplace_back(0.91 + 0.0015 * i, 0.05, 0.05);
        }
        occ.integrateScan(origin, points, {}, 0.0);
        EXPECT_FLOAT_EQ(occ.logOdds(key(9, 0, 0)), 0.85f);
        for (int i = 0; i < 9; ++i) {
            EXPECT_FLOAT_EQ(occ.logOdds(key(i, 0, 0)), -0.4f);
        }
        EXPECT_EQ(occ.size(), 10u);
        // The same rays one by one would saturate both clamps.
        HelixOccupancy raywise;
        for (const auto& p : points) {
            raywise.integrateRay(origin, p, true);
        }
        EXPECT_FLOAT_EQ(raywise.logOdds(key(9, 0, 0)), 3.5f);
        EXPECT_FLOAT_EQ(raywise.logOdds(key(0, 0, 0)), -2.0f);
    }
}

TEST(HelixOccupancy, ScanRangeTruncationAndNoReturns) {
    const Eigen::Vector3d origin(0.05, 0.05, 0.05);

    // A point beyond max range is cut at max range and carved as free.
    HelixOccupancy occ;
    occ.integrateScan(origin, {Eigen::Vector3d(3.05, 0.05, 0.05)}, {}, 1.0);
    EXPECT_TRUE(occ.isFree(key(10, 0, 0)));     // x = 1.05, the cut point
    EXPECT_TRUE(occ.isUnknown(key(11, 0, 0)));
    EXPECT_TRUE(occ.isUnknown(key(30, 0, 0)));  // the far point itself
    EXPECT_EQ(occ.size(), 11u);

    // A no-return direction (not unit length) is carved out to max range.
    HelixOccupancy carve;
    carve.integrateScan(origin, {}, {Eigen::Vector3d(0.0, -7.0, 0.0)}, 1.0);
    EXPECT_TRUE(carve.isFree(key(0, -10, 0)));  // y = -0.95
    EXPECT_TRUE(carve.isUnknown(key(0, -11, 0)));
    EXPECT_EQ(carve.size(), 11u);

    // Without a range limit: points are never cut, no-returns are ignored.
    HelixOccupancy unlimited;
    unlimited.integrateScan(origin, {Eigen::Vector3d(3.05, 0.05, 0.05)},
                            {Eigen::Vector3d(0.0, 1.0, 0.0)}, 0.0);
    EXPECT_TRUE(unlimited.isOccupied(key(30, 0, 0)));
    EXPECT_TRUE(unlimited.isUnknown(key(0, 1, 0)));

    // Bad input is skipped.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    HelixOccupancy bad;
    bad.integrateScan(origin, {Eigen::Vector3d(nan, 0.0, 0.0)},
                      {Eigen::Vector3d::Zero(), Eigen::Vector3d(nan, 1.0, 0.0)}, 2.0);
    EXPECT_EQ(bad.size(), 0u);
}

// ===========================================================================
// Box room
// ===========================================================================

TEST(HelixOccupancy, ClosedRoomStatesAndNoFrontier) {
    HelixOccupancy occ;
    carveRoom(occ, false);

    // Interior: every voxel FREE.
    size_t interior = 0, interior_free = 0;
    for (int ix = -20; ix <= 19; ++ix) {
        for (int iy = -20; iy <= 19; ++iy) {
            for (int iz = 0; iz <= 23; ++iz) {
                ++interior;
                interior_free += occ.isFree(key(ix, iy, iz)) ? 1 : 0;
            }
        }
    }
    EXPECT_EQ(interior, 38400u);
    EXPECT_EQ(interior_free, interior);

    // Walls, floor and ceiling: every face voxel OCCUPIED.
    size_t shell = 0, shell_occupied = 0;
    for (int a = -20; a <= 19; ++a) {
        for (int iz = 0; iz <= 23; ++iz) {
            shell += 4;
            shell_occupied += occ.isOccupied(key(20, a, iz)) ? 1 : 0;
            shell_occupied += occ.isOccupied(key(-21, a, iz)) ? 1 : 0;
            shell_occupied += occ.isOccupied(key(a, 20, iz)) ? 1 : 0;
            shell_occupied += occ.isOccupied(key(a, -21, iz)) ? 1 : 0;
        }
        for (int b = -20; b <= 19; ++b) {
            shell += 2;
            shell_occupied += occ.isOccupied(key(a, b, -1)) ? 1 : 0;
            shell_occupied += occ.isOccupied(key(a, b, 24)) ? 1 : 0;
        }
    }
    EXPECT_EQ(shell, 7040u);
    EXPECT_EQ(shell_occupied, shell);

    // Nothing else was touched: the grid is exactly interior + shell.
    EXPECT_EQ(occ.size(), interior + shell);

    // Outside: UNKNOWN.
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(2.15, 0.05, 1.25)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(-2.35, 0.05, 1.25)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.05, 3.05, 1.25)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.05, 0.05, 2.65)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.05, 0.05, -0.25)));
    EXPECT_TRUE(occ.isUnknown(key(20, 20, 5)));  // wall edge, never hit

    // Position and key queries agree.
    EXPECT_EQ(occ.state(Eigen::Vector3d(1.0, 1.0, 1.0)), HelixOccState::FREE);
    EXPECT_EQ(occ.state(Eigen::Vector3d(2.05, 1.0, 1.0)), HelixOccState::OCCUPIED);

    // A closed room has no frontier, in the flight band or anywhere.
    EXPECT_EQ(occ.frontierVoxels(0.0, kHeight).size(), 0u);
    EXPECT_EQ(occ.frontierVoxels(-10.0, 10.0).size(), 0u);
    EXPECT_EQ(occ.frontierKeys(1.0, 1.4).size(), 0u);
}

TEST(HelixOccupancy, DoorCreatesFrontierOnlyAtOpening) {
    HelixOccupancy occ;
    carveRoom(occ, true);

    // The door voxels are free, the wall around the door still stands.
    EXPECT_TRUE(occ.isFree(key(20, 0, 5)));
    EXPECT_TRUE(occ.isFree(key(20, -5, 0)));
    EXPECT_TRUE(occ.isFree(key(20, 4, 19)));
    EXPECT_TRUE(occ.isOccupied(key(20, 5, 5)));    // door jamb
    EXPECT_TRUE(occ.isOccupied(key(20, -6, 5)));   // door jamb
    // Lintel: rays through the top of the door graze this voxel from below
    // inside the wall layer; the hit must win.
    EXPECT_TRUE(occ.isOccupied(key(20, 0, 20)));
    // Space behind the door is carved, space behind the wall is not.
    EXPECT_TRUE(occ.isFree(Eigen::Vector3d(3.05, 0.05, 1.25)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(3.05, 1.85, 1.25)));

    const std::vector<Key> keys = occ.frontierKeys(0.0, kHeight);
    const std::vector<Eigen::Vector3d> centres = occ.frontierVoxels(0.0, kHeight);
    ASSERT_GT(keys.size(), 0u);
    ASSERT_EQ(keys.size(), centres.size());
    EXPECT_TRUE(std::is_sorted(keys.begin(), keys.end()));

    for (size_t i = 0; i < keys.size(); ++i) {
        const Eigen::Vector3d& c = centres[i];
        EXPECT_TRUE(occ.keyOf(c) == keys[i]);
        // Every frontier voxel is in the opening or behind it, inside the
        // carving range, and never inside the room.
        EXPECT_GT(c.x(), kHalf) << "frontier inside the room at " << c.transpose();
        EXPECT_LE((c - kRoomCentre).norm(), kDoorRange + 0.2);
        EXPECT_TRUE(occ.isFree(keys[i]));
        EXPECT_GE(c.z(), 0.0);
        EXPECT_LE(c.z(), kHeight);
    }

    // The band filter works: a band above the lintel holds no frontier that
    // a lower band does not, and an empty band is empty.
    EXPECT_LT(occ.frontierKeys(1.0, 1.4).size(), keys.size());
    EXPECT_GT(occ.frontierKeys(1.0, 1.4).size(), 0u);
    EXPECT_EQ(occ.frontierKeys(5.0, 6.0).size(), 0u);
    for (const auto& k : occ.frontierKeys(1.0, 1.4)) {
        EXPECT_GE(k.z, 10);
        EXPECT_LE(k.z, 13);
    }
}

TEST(HelixOccupancy, CastRay) {
    HelixOccupancy occ;
    carveRoom(occ, true);

    // Towards the -X wall: OCCUPIED at the wall face (2.0 + 0.05 m away).
    auto r = occ.castRay(kRoomCentre, Eigen::Vector3d(-1.0, 0.0, 0.0), 10.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::OCCUPIED);
    EXPECT_NEAR(r.distance, 2.05, 1e-9);
    EXPECT_TRUE(r.key == key(-21, 0, 12));

    // Through the door: UNKNOWN where the carving stopped. The carved
    // segment ends at x = 4.55 (voxel 45), so voxel 46 starts at x = 4.6.
    r = occ.castRay(kRoomCentre, Eigen::Vector3d(3.0, 0.0, 0.0), 10.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::UNKNOWN);
    EXPECT_NEAR(r.distance, 4.55, 1e-9);
    EXPECT_TRUE(r.key == key(46, 0, 12));

    // Short range: MAX_RANGE through free space.
    r = occ.castRay(kRoomCentre, Eigen::Vector3d(1.0, 0.0, 0.0), 1.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::MAX_RANGE);
    EXPECT_NEAR(r.distance, 1.0, 1e-12);
    EXPECT_TRUE(r.key == key(10, 0, 12));

    // The origin voxel is not tested: starting inside a wall voxel and
    // looking into the room gives a free ray up to the opposite wall.
    r = occ.castRay(Eigen::Vector3d(-2.05, 0.05, 1.25), Eigen::Vector3d(1.0, 0.0, 0.0), 2.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::MAX_RANGE);

    // Degenerate input.
    r = occ.castRay(kRoomCentre, Eigen::Vector3d::Zero(), 5.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::MAX_RANGE);
    EXPECT_EQ(r.distance, 0.0);
    r = occ.castRay(kRoomCentre, Eigen::Vector3d(1.0, 0.0, 0.0), 0.0);
    EXPECT_EQ(r.end, HelixOccupancy::RayEnd::MAX_RANGE);
    EXPECT_EQ(r.distance, 0.0);
}

// ===========================================================================
// Determinism
// ===========================================================================

TEST(HelixVoxelBlocks, HoldsTheValuesOfAMap) {
    // Near voxels, negative ones, and some that are too far away for the table.
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> near(-70, 90);
    std::uniform_int_distribution<int> far(-2000000, 2000000);
    HelixVoxelBlocks<int, 3> blocks(-1);
    std::unordered_map<Key, int, HelixVoxelKeyHash> map;
    std::vector<Key> keys;
    for (int i = 0; i < 20000; ++i) {
        Key key;
        const bool away = i % 50 == 0;
        key.x = away ? far(rng) : near(rng);
        key.y = away ? far(rng) : near(rng);
        key.z = away ? far(rng) : near(rng) / 4;
        keys.push_back(key);
        if (i % 3 == 0) {
            blocks.at(key) = i;
            map[key] = i;
        }
        const Key& other = keys[rng() % keys.size()];
        const int* value = blocks.find(other);
        const auto it = map.find(other);
        ASSERT_EQ(value == nullptr ? -1 : *value, it == map.end() ? -1 : it->second);
    }
    std::size_t held = 0;
    for (std::size_t b = 0; b < blocks.corners().size(); ++b) {
        for (std::size_t k = 0; k < HelixVoxelBlocks<int, 3>::kVolume; ++k) {
            held += blocks.cube(b)[k] >= 0 ? 1 : 0;
        }
    }
    EXPECT_EQ(held, map.size());
    HelixVoxelBlocks<int, 3> moved(std::move(blocks));
    EXPECT_EQ(*moved.find(keys[0]), 0);
    EXPECT_EQ(blocks.find(keys[0]), nullptr);
    blocks.at(keys[0]) = 7;
    blocks = std::move(moved);
    EXPECT_EQ(*blocks.find(keys[0]), 0);
    EXPECT_EQ(moved.find(keys[0]), nullptr);
    blocks.clear();
    EXPECT_EQ(blocks.find(keys[0]), nullptr);
}

TEST(HelixOccupancy, RaysSideBySideMarkWhatSingleRaysVisit) {
    // The dense path walks along many rays at once, the sparse one follows
    // helixTraverseVoxels() ray by ray. Rays of all lengths, some of them along
    // an axis, nearly so, or through the edges of the voxels.
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    HelixOccupancyConfig config;
    HelixOccupancyConfig sparse = config;
    sparse.max_dense_scan_voxels = 0;
    HelixOccupancy a(config);
    HelixOccupancy b(sparse);
    for (int scan = 0; scan < 40; ++scan) {
        Eigen::Vector3d origin(3.0 * uniform(rng), 3.0 * uniform(rng), uniform(rng));
        if (scan % 4 == 0) {
            origin = (origin * 10.0).array().round() / 10.0;
        }
        std::vector<Eigen::Vector3d> hits, directions;
        const int rays = 1 + scan * 13;
        for (int r = 0; r < rays; ++r) {
            Eigen::Vector3d d(uniform(rng), uniform(rng), 0.5 * uniform(rng));
            if (r % 11 == 0) {
                d = Eigen::Vector3d(d.x() > 0.0 ? 1.0 : -1.0, r % 2 == 0 ? 0.0 : 1.0, 0.0);
            }
            if (r % 11 == 1) {
                d[r % 3] = std::pow(10.0, -4.0 - 10.0 * std::fabs(uniform(rng))) * uniform(rng);
            }
            if (r % 3 == 0) {
                directions.push_back(d);
            } else {
                hits.push_back(origin + 6.0 * std::fabs(uniform(rng)) * d);
            }
        }
        a.integrateScan(origin, hits, directions, 4.5);
        b.integrateScan(origin, hits, directions, 4.5);
    }
    EXPECT_GT(a.size(), 10000u);
    EXPECT_EQ(a.size(), b.size());
    EXPECT_TRUE(sameDump(dump(a), dump(b)));
}

TEST(HelixOccupancy, Determinism) {
    // Two identical builds give the same grid and the same frontier list.
    HelixOccupancy a, b;
    carveRoom(a, true);
    carveRoom(b, true);
    EXPECT_TRUE(sameDump(dump(a), dump(b)));
    const auto fa = a.frontierKeys(0.0, kHeight);
    const auto fb = b.frontierKeys(0.0, kHeight);
    ASSERT_EQ(fa.size(), fb.size());
    for (size_t i = 0; i < fa.size(); ++i) {
        EXPECT_TRUE(fa[i] == fb[i]);
    }

    // The dense and the hash-map de-duplication paths agree exactly.
    HelixOccupancyConfig sparse_cfg;
    sparse_cfg.max_dense_scan_voxels = 0;
    HelixOccupancy sparse(sparse_cfg);
    carveRoom(sparse, true);
    EXPECT_TRUE(sameDump(dump(a), dump(sparse)));
    const auto fs = sparse.frontierKeys(0.0, kHeight);
    ASSERT_EQ(fa.size(), fs.size());
    for (size_t i = 0; i < fa.size(); ++i) {
        EXPECT_TRUE(fa[i] == fs[i]);
    }

    // The order of the points inside a scan does not matter.
    Scan scan = roomScan(true);
    std::reverse(scan.hits.begin(), scan.hits.end());
    std::reverse(scan.no_returns.begin(), scan.no_returns.end());
    HelixOccupancy reversed;
    reversed.integrateScan(kRoomCentre, scan.hits, scan.no_returns, kDoorRange);
    EXPECT_TRUE(sameDump(dump(a), dump(reversed)));

    // A second identical scan moves every voxel one more step and keeps
    // the states (free stays free, occupied stays occupied).
    carveRoom(a, true);
    EXPECT_EQ(a.size(), b.size());
    EXPECT_FLOAT_EQ(a.logOdds(key(0, 0, 12)), -0.8f);
    EXPECT_FLOAT_EQ(a.logOdds(key(-21, 0, 12)), 1.7f);
    EXPECT_EQ(a.frontierKeys(0.0, kHeight).size(), fa.size());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
