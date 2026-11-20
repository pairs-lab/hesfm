/**
 * @file test_helix_nbvp.cpp
 * @brief Unit tests of the NBVP port (src/tools/helix_sim/nbvp, Apache-2.0)
 *        and its map adapter and policy (BSD-3): the four-plane frustum
 *        against the pinhole camera, the ray rules against octomap's
 *        computeRayKeys, the swept-box line check, the node gain, the planner
 *        loop rules, determinism, and one episode on the level_easy world.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>

#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/executor.h"
#include "helix_sim/layers.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/nbvp/nbvp_planner.h"
#include "helix_sim/nbvp_map.h"
#include "helix_sim/nbvp_policy.h"
#include "helix_sim/policies.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include "hesfm/helix_occupancy.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace helix_sim;
using hesfm::HelixOccupancy;
using hesfm::HelixVoxelKey;
using nbvInspection::CellStatus;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRes = 0.1;

#ifndef HELIX_SIM_SOURCE_DIR
#define HELIX_SIM_SOURCE_DIR "."
#endif

std::string sourcePath(const std::string& relative) {
    return std::string(HELIX_SIM_SOURCE_DIR) + "/" + relative;
}

bool exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

Eigen::Vector3d centre(int i, int j, int k) {
    HelixVoxelKey key;
    key.x = i;
    key.y = j;
    key.z = k;
    return hesfm::helixVoxelCenter(key, kRes);
}

void setFree(HelixOccupancy& grid, int i, int j, int k) {
    const Eigen::Vector3d c = centre(i, j, k);
    grid.integrateRay(c, c, false);  // a zero-length ray: one miss on its voxel
}

void setOccupied(HelixOccupancy& grid, int i, int j, int k) {
    const Eigen::Vector3d c = centre(i, j, k);
    for (int n = 0; n < 4; ++n) {
        grid.integrateRay(c, c, true);  // hits: log-odds above the threshold
    }
}

void setFreeBox(HelixOccupancy& grid, int i0, int i1, int j0, int j1, int k0, int k1) {
    for (int i = i0; i <= i1; ++i) {
        for (int j = j0; j <= j1; ++j) {
            for (int k = k0; k <= k1; ++k) {
                setFree(grid, i, j, k);
            }
        }
    }
}

/// The seeded stream of the tests.
class TestRandom : public nbvInspection::RandomSource {
public:
    explicit TestRandom(uint64_t seed) : rng_(seed) {}
    double uniform01() override { return rng_.uniform(); }

private:
    SimRng rng_;
};

/// octomap's OcTreeBaseImpl::computeRayKeys (commit 17c3faf, BSD-3-Clause,
/// Copyright (c) 2009-2013 K. M. Wurm and A. Hornung, University of Freiburg;
/// the license text is in src/tools/helix_sim/nbvp/NOTICE), transcribed for
/// a grid with origin 0 with the float point3d of octomap (this file is
/// compiled without fused multiply-adds): the start voxel is on the ray, the
/// end voxel is not, one voxel gives an empty ray, and the walk stops early
/// once the crossing distance passes the length. Written apart from the
/// adapter's walk (nbvp_map.cpp), as a second transcription of the source.
HelixVoxelKey octomapKeyOf(float x, float y, float z, double resolution) {
    const double resolution_factor = 1. / resolution;
    HelixVoxelKey k;
    k.x = static_cast<int>(std::floor(resolution_factor * x));
    k.y = static_cast<int>(std::floor(resolution_factor * y));
    k.z = static_cast<int>(std::floor(resolution_factor * z));
    return k;
}

std::vector<HelixVoxelKey> octomapRayKeys(const Eigen::Vector3d& origin_d,
                                          const Eigen::Vector3d& end_d, double resolution) {
    std::vector<HelixVoxelKey> ray;
    const Eigen::Vector3f origin = origin_d.cast<float>();  // pointEigenToOctomap
    const Eigen::Vector3f end = end_d.cast<float>();
    const HelixVoxelKey key_origin = octomapKeyOf(origin.x(), origin.y(), origin.z(), resolution);
    const HelixVoxelKey key_end = octomapKeyOf(end.x(), end.y(), end.z(), resolution);
    if (key_origin == key_end) {
        return ray;
    }
    ray.push_back(key_origin);
    Eigen::Vector3f direction = end - origin;
    const float norm_sq = direction.x() * direction.x() + direction.y() * direction.y() +
                          direction.z() * direction.z();
    const float length = static_cast<float>(std::sqrt(static_cast<double>(norm_sq)));
    direction /= length;
    int step[3];
    double tMax[3];
    double tDelta[3];
    int current[3] = {key_origin.x, key_origin.y, key_origin.z};
    const int target[3] = {key_end.x, key_end.y, key_end.z};
    for (int i = 0; i < 3; ++i) {
        step[i] = direction(i) > 0.0 ? 1 : (direction(i) < 0.0 ? -1 : 0);
        if (step[i] != 0) {
            double voxelBorder = (double(current[i]) + 0.5) * resolution;  // keyToCoord
            voxelBorder += (float)(step[i] * resolution * 0.5);
            tMax[i] = (voxelBorder - origin(i)) / direction(i);
            tDelta[i] = resolution / std::fabs(direction(i));
        } else {
            tMax[i] = std::numeric_limits<double>::max();
            tDelta[i] = std::numeric_limits<double>::max();
        }
    }
    while (true) {
        int dim;
        if (tMax[0] < tMax[1]) {
            dim = tMax[0] < tMax[2] ? 0 : 2;
        } else {
            dim = tMax[1] < tMax[2] ? 1 : 2;
        }
        current[dim] += step[dim];
        tMax[dim] += tDelta[dim];
        if (current[0] == target[0] && current[1] == target[1] && current[2] == target[2]) {
            break;
        }
        const double dist = std::min(std::min(tMax[0], tMax[1]), tMax[2]);
        if (dist > length) {
            break;
        }
        HelixVoxelKey k;
        k.x = current[0];
        k.y = current[1];
        k.z = current[2];
        ray.push_back(k);
    }
    return ray;
}

/// OctomapWorld::getLineStatus on a key ray.
CellStatus referenceLineStatus(const HelixNbvpMap& map, const std::vector<HelixVoxelKey>& ray) {
    for (const HelixVoxelKey& key : ray) {
        const CellStatus s = map.statusOf(key);
        if (s != CellStatus::kFree) {
            return s;
        }
    }
    return CellStatus::kFree;
}

/// OctomapWorld::getVisibility (stop_at_unknown_cell false) on a key ray.
CellStatus referenceVisibility(const HelixNbvpMap& map, const std::vector<HelixVoxelKey>& ray,
                               const HelixVoxelKey& tested) {
    for (const HelixVoxelKey& key : ray) {
        if (key != tested && map.statusOf(key) == CellStatus::kOccupied) {
            return CellStatus::kOccupied;
        }
    }
    return CellStatus::kFree;
}

/// The protocol platform as upstream parameters (box +- 10 m around 0).
nbvInspection::Params platformParams(double gain_range) {
    NbvpPolicyConfig config;
    config.gain_range = gain_range;
    config.margin_xy = 10.0;
    nbvInspection::Params p = nbvpParams(config, 0.0, 0.0);
    p.camBoundNormals_ = nbvInspection::cameraBoundNormals(p.camPitch_, p.camHorizontal_,
                                                           p.camVertical_);
    return p;
}

}  // namespace

// =============================================================================
// Frustum
// =============================================================================

TEST(NbvpFrustum, FourPlanesAreThePinholeFrustumOfTheCamera) {
    CameraModel camera;  // 212 x 120, 87 x 58 deg, pitched 20 deg down
    const std::vector<std::vector<Eigen::Vector3d> > normals =
        nbvInspection::cameraBoundNormals({camera.mount_pitch_deg}, {camera.hfov_deg},
                                          {camera.vfov_deg});
    ASSERT_EQ(normals.size(), 1u);
    ASSERT_EQ(normals[0].size(), 4u);
    const double margin = 0.70711 * kRes;  // the gain's margin, SQRT2 * resolution
    SimRng rng(11);
    int inside = 0;
    int outside = 0;
    int boundary = 0;
    int inside_margin = 0;
    for (int n = 0; n < 40000; ++n) {
        const double yaw = rng.uniform(-kPi, kPi);
        const Eigen::Isometry3d body = makeBodyPose(rng.uniform(-3, 3), rng.uniform(-3, 3),
                                                    rng.uniform(0.5, 2.0), yaw);
        const Eigen::Vector3d point = body.translation() + Eigen::Vector3d(rng.uniform(-4, 4),
                                                                           rng.uniform(-4, 4),
                                                                           rng.uniform(-3, 3));
        const Eigen::Vector3d dir = point - body.translation();
        double min_value = std::numeric_limits<double>::infinity();
        for (const Eigen::Vector3d& n0 : normals[0]) {
            const Eigen::Vector3d nr =
                (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * n0).normalized();
            min_value = std::min(min_value, dir.dot(nr));
        }
        double u = 0.0, v = 0.0, range = 0.0;
        const bool in_image = camera.project(body, point, u, v, range);
        if (std::fabs(min_value) < 1e-9) {
            ++boundary;
            continue;
        }
        const bool in_planes = min_value > 0.0;
        EXPECT_EQ(in_planes, in_image) << "point " << point.transpose() << " yaw " << yaw;
        (in_planes ? inside : outside) += 1;
        if (min_value >= margin) {
            ++inside_margin;
            EXPECT_TRUE(in_image);
        }
    }
    EXPECT_GT(inside, 2000);
    EXPECT_GT(outside, 20000);
    EXPECT_GT(inside_margin, 1000);
    EXPECT_LT(boundary, 5);

    // The edges at yaw 0: 9 deg above the horizon, 49 deg below, +-43.5 deg
    // on the boresight plane.
    const auto inPlanes = [&](double elevation_deg, double azimuth_deg) {
        const double e = elevation_deg * kPi / 180.0;
        const double a = azimuth_deg * kPi / 180.0;
        // A direction in the sensor frame, then rotated by the mount.
        const Eigen::Vector3d sensor(std::cos(e) * std::cos(a), std::cos(e) * std::sin(a),
                                     std::sin(e));
        const Eigen::Vector3d body = camera.mountRotation() * sensor;
        for (const Eigen::Vector3d& n0 : normals[0]) {
            if (body.dot(n0) < 0.0) {
                return false;
            }
        }
        return true;
    };
    // Elevation in the sensor frame: +-29 deg about the boresight.
    EXPECT_TRUE(inPlanes(28.9, 0.0));
    EXPECT_FALSE(inPlanes(29.1, 0.0));
    EXPECT_TRUE(inPlanes(-28.9, 0.0));
    EXPECT_FALSE(inPlanes(-29.1, 0.0));
    EXPECT_TRUE(inPlanes(0.0, 43.4));
    EXPECT_FALSE(inPlanes(0.0, 43.6));
    EXPECT_TRUE(inPlanes(0.0, -43.4));
    EXPECT_FALSE(inPlanes(0.0, -43.6));
    // In the body frame the top edge is 9 deg above the horizon.
    const auto bodyInPlanes = [&](double elevation_deg) {
        const double e = elevation_deg * kPi / 180.0;
        const Eigen::Vector3d d(std::cos(e), 0.0, std::sin(e));
        for (const Eigen::Vector3d& n0 : normals[0]) {
            if (d.dot(n0) < 0.0) {
                return false;
            }
        }
        return true;
    };
    EXPECT_TRUE(bodyInPlanes(8.9));
    EXPECT_FALSE(bodyInPlanes(9.1));
    EXPECT_TRUE(bodyInPlanes(-48.9));
    EXPECT_FALSE(bodyInPlanes(-49.1));
}

// =============================================================================
// Ray rules
// =============================================================================

TEST(NbvpRays, KeysAreThoseOfOctomapComputeRayKeys) {
    HelixOccupancy grid;
    const HelixNbvpMap map(grid);
    // Hand cases.
    EXPECT_TRUE(map.rayKeys(centre(3, 1, 2), centre(3, 1, 2) + Eigen::Vector3d(0.02, -0.01, 0.03))
                    .empty());  // one voxel: an empty ray
    const std::vector<HelixVoxelKey> two = map.rayKeys(centre(0, 0, 0), centre(1, 0, 0));
    ASSERT_EQ(two.size(), 1u);  // the start voxel only
    EXPECT_EQ(two[0], (HelixVoxelKey{0, 0, 0}));
    const std::vector<HelixVoxelKey> five = map.rayKeys(centre(0, 0, 0), centre(5, 0, 0));
    ASSERT_EQ(five.size(), 5u);  // 0..4, the end voxel 5 left out
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(five[static_cast<std::size_t>(i)], (HelixVoxelKey{i, 0, 0}));
    }
    // Random segments: the same keys in the same order as the transcription.
    // Independent check: the exact traversal (helixTraverseVoxels, double,
    // driven by the end key) of the float points, without its end voxel,
    // differs only where octomap's float walk rounds a crossing.
    const auto exactKeys = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
        std::vector<HelixVoxelKey> keys;
        hesfm::helixTraverseVoxels(a.cast<float>().cast<double>(), b.cast<float>().cast<double>(),
                                   kRes, [&](const HelixVoxelKey& key, double) {
                                       keys.push_back(key);
                                       return true;
                                   });
        keys.pop_back();
        return keys;
    };
    SimRng rng(5);
    int compared = 0;
    int mismatches = 0;
    int exact_mismatches = 0;
    for (int n = 0; n < 5000; ++n) {
        const Eigen::Vector3d a(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-1, 3));
        Eigen::Vector3d b = a;
        const double scale = n % 5 == 0 ? 0.15 : 4.0;  // short ones too
        b += Eigen::Vector3d(rng.uniform(-scale, scale), rng.uniform(-scale, scale),
                             rng.uniform(-scale, scale));
        const std::vector<HelixVoxelKey> ours = map.rayKeys(a, b);
        const std::vector<HelixVoxelKey> ref = octomapRayKeys(a, b, kRes);
        ++compared;
        mismatches += ours != ref ? 1 : 0;
        exact_mismatches += ours != exactKeys(a, b) ? 1 : 0;
    }
    EXPECT_EQ(compared, 5000);
    EXPECT_EQ(mismatches, 0);
    EXPECT_LE(exact_mismatches, 5);
    std::printf("[ INFO     ] %d of 5000 rays differ from the transcription, %d from the exact walk\n",
                mismatches, exact_mismatches);

    // On voxel faces, octomap's keys: rays in the flight plane z = 1.2, in
    // the planes of the gain lattice (the sums of 0.1 from 0, here 0.6, 0.7
    // and 0.8999999999999999) and on other faces are keyed floor(10 z) of the
    // float z, as in the transcription.
    double z09 = 0.0;
    for (int n = 0; n < 9; ++n) {
        z09 += kRes;
    }
    for (double z : {1.2, 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1, 0.7, z09, 0.5, 2.4}) {
        for (int n = 0; n < 200; ++n) {
            const Eigen::Vector3d a(rng.uniform(-2, 2), rng.uniform(-2, 2), z);
            const Eigen::Vector3d b =
                n % 2 == 0 ? Eigen::Vector3d(rng.uniform(-2, 2), rng.uniform(-2, 2), z)
                           : Eigen::Vector3d(rng.uniform(-2, 2), rng.uniform(-2, 2),
                                             rng.uniform(-1, 3));
            EXPECT_TRUE(map.rayKeys(a, b) == octomapRayKeys(a, b, kRes)) << "z " << z;
        }
    }
    const std::vector<HelixVoxelKey> plane =
        map.rayKeys(Eigen::Vector3d(0.05, 0.0, 1.2), Eigen::Vector3d(1.55, 0.0, 1.2));
    ASSERT_EQ(plane.size(), 15u);
    for (const HelixVoxelKey& k : plane) {
        EXPECT_EQ(k.z, 12);  // [1.2, 1.3), not the simulator's floor(1.2 / 0.1) = 11
    }
}

TEST(NbvpRays, LineStatusAndVisibilityRules) {
    // A row of ten voxels along x at (j, k) = (0, 12).
    const auto row = [](const std::vector<int>& unknown, const std::vector<int>& occupied) {
        HelixOccupancy grid;
        for (int i = 0; i < 10; ++i) {
            if (std::find(unknown.begin(), unknown.end(), i) != unknown.end()) {
                continue;
            }
            if (std::find(occupied.begin(), occupied.end(), i) != occupied.end()) {
                setOccupied(grid, i, 0, 12);
            } else {
                setFree(grid, i, 0, 12);
            }
        }
        return grid;
    };
    const Eigen::Vector3d a = centre(0, 0, 12);
    const Eigen::Vector3d b = centre(9, 0, 12);
    {
        const HelixOccupancy g = row({}, {});
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatus(a, b), CellStatus::kFree);
        EXPECT_EQ(m.getVisibility(a, b, false), CellStatus::kFree);
    }
    {  // the end voxel is not on the ray
        const HelixOccupancy g = row({}, {9});
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatus(a, b), CellStatus::kFree);
        EXPECT_EQ(m.getVisibility(a, b, false), CellStatus::kFree);
        const HelixOccupancy g2 = row({9}, {});
        const HelixNbvpMap m2(g2);
        EXPECT_EQ(m2.getLineStatus(a, b), CellStatus::kFree);
    }
    {  // the start voxel is on the ray
        const HelixOccupancy g = row({0}, {});
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatus(a, b), CellStatus::kUnknown);
        EXPECT_EQ(m.getVisibility(a, b, false), CellStatus::kFree);
        EXPECT_EQ(m.getVisibility(a, b, true), CellStatus::kUnknown);
        const HelixOccupancy g2 = row({}, {0});
        const HelixNbvpMap m2(g2);
        EXPECT_EQ(m2.getLineStatus(a, b), CellStatus::kOccupied);
        EXPECT_EQ(m2.getVisibility(a, b, false), CellStatus::kOccupied);
    }
    {  // the first voxel that is not free decides the line; unknown is transparent
        const HelixOccupancy g = row({4}, {6});
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatus(a, b), CellStatus::kUnknown);
        EXPECT_EQ(m.getVisibility(a, b, false), CellStatus::kOccupied);
        EXPECT_EQ(m.getVisibility(a, b, true), CellStatus::kUnknown);
        const HelixOccupancy g2 = row({6}, {4});
        const HelixNbvpMap m2(g2);
        EXPECT_EQ(m2.getLineStatus(a, b), CellStatus::kOccupied);
        EXPECT_EQ(m2.getVisibility(a, b, false), CellStatus::kOccupied);
    }
    {  // start and end in one voxel: an empty ray, free even when unknown
        const HelixOccupancy g = row({3}, {});
        const HelixNbvpMap m(g);
        const Eigen::Vector3d p = centre(3, 0, 12);
        EXPECT_EQ(m.getLineStatus(p, p + Eigen::Vector3d(0.03, 0.0, 0.0)), CellStatus::kFree);
        EXPECT_EQ(m.getVisibility(p, p, true), CellStatus::kFree);
    }

    // Random grids: the adapter against the octomap rules on the reference rays.
    SimRng rng(9);
    HelixOccupancy grid;
    for (int i = -15; i < 15; ++i) {
        for (int j = -15; j < 15; ++j) {
            for (int k = 0; k < 25; ++k) {
                const double u = rng.uniform();
                if (u < 0.12) {
                    setOccupied(grid, i, j, k);
                } else if (u < 0.85) {
                    setFree(grid, i, j, k);
                }  // else unknown
            }
        }
    }
    const HelixNbvpMap map(grid);
    int lines[3] = {0, 0, 0};
    int views[3] = {0, 0, 0};
    for (int n = 0; n < 4000; ++n) {
        const Eigen::Vector3d s(rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(0.1, 2.4));
        const Eigen::Vector3d e(rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(0.1, 2.4));
        const Eigen::Vector3d e_short = s + 0.04 * (e - s);  // a few voxels
        for (const Eigen::Vector3d& end : {e, e_short}) {
            const std::vector<HelixVoxelKey> ray = octomapRayKeys(s, end, kRes);
            const CellStatus line = map.getLineStatus(s, end);
            const CellStatus view = map.getVisibility(s, end, false);
            EXPECT_EQ(line, referenceLineStatus(map, ray));
            const Eigen::Vector3f end_f = end.cast<float>();
            EXPECT_EQ(view, referenceVisibility(map, ray,
                                                octomapKeyOf(end_f.x(), end_f.y(), end_f.z(), kRes)));
            ++lines[static_cast<int>(line)];
            ++views[static_cast<int>(view)];
        }
    }
    // Every outcome occurs.
    EXPECT_GT(lines[0], 50);
    EXPECT_GT(lines[1], 50);
    EXPECT_GT(lines[2], 50);
    EXPECT_GT(views[0], 50);
    EXPECT_GT(views[1], 50);
    EXPECT_EQ(views[2], 0);  // unknown is transparent
}

// =============================================================================
// Swept robot box
// =============================================================================

TEST(NbvpBox, LineCheckSweepsTheRobotBox) {
    HelixOccupancy empty;
    const HelixNbvpMap lattice(empty);
    // 0.6 x 0.6 x 0 at 0.1 m: step 0.6 / ceil(0.601 / 0.1) = 0.6 / 7; the
    // repeated addition of the original loop ends at 0.2143 (the eighth value
    // rounds to 0.30000000000000004 > 0.3), so 7 x 7 x 1 offsets.
    const std::vector<Eigen::Vector3d> offsets =
        lattice.boxOffsets(Eigen::Vector3d(0.6, 0.6, 0.0));
    ASSERT_EQ(offsets.size(), 49u);
    EXPECT_DOUBLE_EQ(offsets.front().x(), -0.3);
    EXPECT_DOUBLE_EQ(offsets.front().y(), -0.3);
    EXPECT_EQ(offsets.front().z(), 0.0);
    EXPECT_NEAR(offsets.back().x(), -0.3 + 6.0 * 0.6 / 7.0, 1e-12);
    EXPECT_NEAR(offsets.back().y(), -0.3 + 6.0 * 0.6 / 7.0, 1e-12);
    for (const Eigen::Vector3d& o : offsets) {
        EXPECT_EQ(o.z(), 0.0);
    }
    // A zero box: the line itself.
    EXPECT_EQ(lattice.boxOffsets(Eigen::Vector3d::Zero()).size(), 1u);

    // A free slab in the voxel layer of the flight plane: octomap keys z =
    // 1.2 m into [1.2, 1.3) (10 * 1.2 = 12; see NbvpKeying).
    EXPECT_EQ(lattice.searchKey(Eigen::Vector3d(0.0, 0.0, 1.2)).z, 12);
    const auto slab = [](int occupied_j, bool unknown) {
        HelixOccupancy g;
        setFreeBox(g, -10, 30, -10, 10, 12, 12);
        if (occupied_j != 999) {
            const HelixVoxelKey key{7, occupied_j, 12};
            HelixOccupancy fresh;
            for (const auto& kv : g.voxels()) {
                if (kv.first == key) {
                    continue;
                }
                const Eigen::Vector3d c = hesfm::helixVoxelCenter(kv.first, kRes);
                fresh.integrateRay(c, c, false);
            }
            if (!unknown) {
                setOccupied(fresh, 7, occupied_j, 12);
            }
            return fresh;
        }
        return g;
    };
    // The line along the voxel centres y = 0.05: the offsets reach y = -0.25
    // (j = -3) to 0.2643 (j = 2).
    const Eigen::Vector3d start(0.05, 0.05, 1.2);
    const Eigen::Vector3d end(1.55, 0.05, 1.2);
    const Eigen::Vector3d box(0.6, 0.6, 0.0);
    {
        const HelixOccupancy g = slab(999, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kFree);
        // Out of the slab: the layer below is unknown, a box with height fails.
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, Eigen::Vector3d(0.6, 0.6, 0.2)),
                  CellStatus::kUnknown);
    }
    // An obstacle at x in [0.7, 0.8) and y in [0.2, 0.3): inside the box.
    {
        const HelixOccupancy g = slab(2, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kOccupied);
        EXPECT_EQ(m.getLineStatus(start, end), CellStatus::kFree);  // the centre line misses it
    }
    {
        const HelixOccupancy g = slab(-3, false);  // y in [-0.3, -0.2)
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kOccupied);
    }
    {
        const HelixOccupancy g = slab(-3, true);  // the same voxel unknown
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kUnknown);
    }
    // Outside the swept lattice: y in [0.3, 0.4) and [-0.4, -0.3).
    for (int j : {3, -4}) {
        const HelixOccupancy g = slab(j, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kFree) << "j " << j;
    }
    // On the face y = 0 the offset -0.3 is the float -0.30000001 in
    // octomap's ray keys: it falls into [-0.4, -0.3), so j = -4 is swept too.
    const Eigen::Vector3d face_start(0.05, 0.0, 1.2);
    const Eigen::Vector3d face_end(1.55, 0.0, 1.2);
    for (int j : {-4, 2}) {
        const HelixOccupancy g = slab(j, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(face_start, face_end, box), CellStatus::kOccupied)
            << "j " << j;
    }
    {
        const HelixOccupancy g = slab(3, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(face_start, face_end, box), CellStatus::kFree);
    }
}

// =============================================================================
// Keying on voxel faces (a platform adaptation, see nbvp_map.h)
// =============================================================================

TEST(NbvpKeying, FlightPlaneIsKeyedAsOctomapKeysIt) {
    // The simulator carves with floor(1.2 / 0.1) = 11; octomap keys
    // floor(1.2 * (1 / 0.1)) = 12, in double (search) and after the float
    // cast of point3d (computeRayKeys). The adapter keys as octomap.
    HelixOccupancy empty;
    const HelixNbvpMap keys(empty);
    const Eigen::Vector3d on_plane(0.05, 0.05, 1.2);
    EXPECT_EQ(empty.keyOf(on_plane).z, 11);
    EXPECT_EQ(static_cast<int>(std::floor(1.2 * (1.0 / kRes))), 12);
    EXPECT_EQ(static_cast<int>(
                  std::floor(static_cast<double>(static_cast<float>(1.2)) * (1.0 / kRes))),
              12);
    EXPECT_EQ(keys.searchKey(on_plane).z, 12);
    EXPECT_EQ(keys.pointKey(on_plane).z, 12);
    const Eigen::Vector3d start(0.05, 0.0, 1.2);
    const Eigen::Vector3d end(1.55, 0.0, 1.2);
    const Eigen::Vector3d box(0.6, 0.6, 0.0);
    const std::vector<HelixVoxelKey> octomap_ray = octomapRayKeys(start, end, kRes);
    ASSERT_EQ(octomap_ray.size(), 15u);
    EXPECT_TRUE(keys.rayKeys(start, end) == octomap_ray);
    for (const HelixVoxelKey& k : octomap_ray) {
        EXPECT_EQ(k.z, 12);
    }
    const auto slabs = [](bool occupied_11, bool occupied_12) {
        HelixOccupancy g;
        for (int i = -10; i <= 30; ++i) {
            for (int j = -10; j <= 10; ++j) {
                occupied_11 ? setOccupied(g, i, j, 11) : setFree(g, i, j, 11);
                occupied_12 ? setOccupied(g, i, j, 12) : setFree(g, i, j, 12);
            }
        }
        return g;
    };
    {  // free below the face, occupied above: the layer above decides, as in octomap
        const HelixOccupancy g = slabs(false, true);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kOccupied);
        EXPECT_EQ(m.getVisibility(start, end, false), CellStatus::kOccupied);
        EXPECT_EQ(m.getCellStatusPoint(start), CellStatus::kOccupied);
        EXPECT_EQ(referenceLineStatus(m, octomap_ray), CellStatus::kOccupied);
    }
    {  // and the other way round
        const HelixOccupancy g = slabs(true, false);
        const HelixNbvpMap m(g);
        EXPECT_EQ(m.getLineStatusBoundingBox(start, end, box), CellStatus::kFree);
        EXPECT_EQ(m.getVisibility(start, end, false), CellStatus::kFree);
        EXPECT_EQ(m.getCellStatusPoint(start), CellStatus::kFree);
        EXPECT_EQ(referenceLineStatus(m, octomap_ray), CellStatus::kFree);
    }
}

TEST(NbvpKeying, GainLatticeReadsTheLayersOctomapReads) {
    // The z loop of RrtTree::gain for a node at the flight height 1.2 m with
    // the range 4.5 m: it starts at the box floor 0 and adds 0.1 per step.
    HelixOccupancy empty;
    const HelixNbvpMap keys(empty);
    std::vector<int> read(40, 0);
    int values = 0;
    int carving_differs = 0;
    for (double z = std::max(1.2 - 4.5, 0.0); z < std::min(1.2 + 4.5, 4.0); z += kRes) {
        ++values;
        const Eigen::Vector3d p(0.05, 0.05, z);
        const int k = keys.searchKey(p).z;
        EXPECT_EQ(k, static_cast<int>(std::floor(z * (1.0 / kRes))));  // OcTree::search
        ++read[static_cast<std::size_t>(k)];
        carving_differs += empty.keyOf(p).z != k ? 1 : 0;
    }
    EXPECT_EQ(values, 40);
    for (int k = 0; k < 40; ++k) {
        EXPECT_EQ(read[static_cast<std::size_t>(k)],
                  (k == 7 || k == 9) ? 2 : ((k == 8 || k == 11) ? 0 : 1))
            << "k " << k;
    }
    // The simulator's floor(z / 0.1) would read other layers at 4 values
    // (z = 0.6, 0.7, 0.9, 1.2): layer 5 twice and layer 12 never.
    EXPECT_EQ(carving_differs, 4);

    // Through the planner's gain: everything in range known free except one
    // layer. The same lattice in z (range 2 m still reaches below the floor).
    const auto onlyLayerUnknown = [](int layer) {
        HelixOccupancy g;
        for (int i = -21; i <= 21; ++i) {
            for (int j = -21; j <= 21; ++j) {
                for (int k = 0; k < 40; ++k) {
                    if (k != layer) {
                        setFree(g, i, j, k);
                    }
                }
            }
        }
        return g;
    };
    nbvInspection::Params p = platformParams(2.0);
    ASSERT_DOUBLE_EQ(p.minZ_, 0.0);
    const nbvInspection::StateVec node(0.05, 0.05, 1.2, 0.0);
    const auto gainOf = [&](const HelixOccupancy& g) {
        const HelixNbvpMap map(g);
        nbvInspection::RrtTree tree;
        tree.setParams(p);
        tree.setMap(&map);
        return tree.gain(node);
    };
    EXPECT_EQ(gainOf(onlyLayerUnknown(8)), 0.0);  // never read
    EXPECT_EQ(gainOf(onlyLayerUnknown(11)), 0.0);  // never read
    EXPECT_GT(gainOf(onlyLayerUnknown(7)), 0.0);
    EXPECT_GT(gainOf(onlyLayerUnknown(12)), 0.0);
    EXPECT_GT(gainOf(onlyLayerUnknown(13)), 0.0);
}

// =============================================================================
// Node gain
// =============================================================================

TEST(NbvpGain, CountsVisibleUnknownLatticePointsTimesTheVoxelVolume) {
    // The node sits on a voxel centre and the range is a multiple of the
    // resolution, so the gain lattice is the voxel centres: every unknown
    // voxel in view counts once, 0.001 m^3.
    const nbvInspection::StateVec node(0.05, 0.05, 1.25, 0.0);
    // Everything within 2.5 m is known free except the block B: x [1.0,
    // 1.3), y [-0.2, 0.2), z [1.0, 1.2), 24 voxels, 5 to 12 deg below the
    // horizon in front of the camera.
    const auto isB = [](int i, int j, int k) {
        return i >= 10 && i <= 12 && j >= -2 && j <= 1 && k >= 10 && k <= 11;
    };
    const auto isShell = [](int i, int j, int k) {  // x [0.5, 0.6) in front of B
        return i == 5 && j >= -2 && j <= 1 && k >= 10 && k <= 11;
    };
    const auto build = [&](bool shell, bool wall) {
        HelixOccupancy g;
        for (int i = -25; i <= 25; ++i) {
            for (int j = -25; j <= 25; ++j) {
                for (int k = -13; k <= 37; ++k) {
                    if (isB(i, j, k) || (shell && isShell(i, j, k))) {
                        continue;
                    }
                    if (wall && i == 5) {
                        setOccupied(g, i, j, k);
                    } else {
                        setFree(g, i, j, k);
                    }
                }
            }
        }
        return g;
    };
    const auto gainOf = [&](const HelixOccupancy& g, const nbvInspection::StateVec& s,
                            double range) {
        nbvInspection::Params p = platformParams(range);
        p.minZ_ = -10.0;  // keep the lattice on the voxel centres in z too
        p.maxZ_ = 10.0;
        const HelixNbvpMap map(g);
        nbvInspection::RrtTree tree;
        tree.setParams(p);
        tree.setMap(&map);
        return tree.gain(s);
    };
    const HelixOccupancy plain = build(false, false);
    EXPECT_NEAR(gainOf(plain, node, 2.0), 24 * 1e-3, 1e-12);
    // Range 1.2 m: the layer i = 12 (1.2 m ahead, 0.1 m or more off the
    // axis) is out of range, 16 voxels are left.
    EXPECT_NEAR(gainOf(plain, node, 1.2), 16 * 1e-3, 1e-12);
    // Turned away: nothing unknown in view.
    nbvInspection::StateVec back = node;
    back[3] = kPi;
    EXPECT_NEAR(gainOf(plain, back, 2.0), 0.0, 1e-12);
    // An unknown shell in front of B counts itself and hides nothing.
    const HelixOccupancy shell = build(true, false);
    EXPECT_NEAR(gainOf(shell, node, 2.0), (24 + 8) * 1e-3, 1e-12);
    // An occupied wall at x [0.5, 0.6) hides B: no gain.
    const HelixOccupancy wall = build(false, true);
    EXPECT_NEAR(gainOf(wall, node, 2.0), 0.0, 1e-12);
}

// =============================================================================
// Planner loop
// =============================================================================

namespace {

/// The flight layer [1.2, 1.3) (octomap keys z = 1.2 into it) free over
/// x, y in [-1.0, 3.0) x [-1.0, 1.0), everything else unknown.
HelixOccupancy corridorSlab() {
    HelixOccupancy g;
    setFreeBox(g, -10, 29, -10, 9, 12, 12);
    return g;
}

nbvInspection::Params loopParams() {
    nbvInspection::Params p = platformParams(1.5);
    return p;
}

}  // namespace

TEST(NbvpPlanner, SameSeedSameTreesAndGoals) {
    const HelixOccupancy g = corridorSlab();
    const HelixNbvpMap map(g);
    const auto run = [&](uint64_t seed) {
        nbvInspection::Planner planner(loopParams());
        TestRandom random(seed);
        std::vector<nbvInspection::PlanResult> out;
        nbvInspection::StateVec root(0.0, 0.0, 1.2, 0.3);
        for (int c = 0; c < 3; ++c) {
            out.push_back(planner.plan(map, random, root));
            if (out.back().path.size() >= 2) {
                root = out.back().path.back();
            }
        }
        return out;
    };
    const std::vector<nbvInspection::PlanResult> a = run(3);
    const std::vector<nbvInspection::PlanResult> b = run(3);
    const std::vector<nbvInspection::PlanResult> c = run(4);
    ASSERT_EQ(a.size(), b.size());
    bool differs = false;
    for (std::size_t n = 0; n < a.size(); ++n) {
        EXPECT_EQ(a[n].outcome, nbvInspection::PlanOutcome::BEST_EDGE);
        EXPECT_EQ(a[n].outcome, b[n].outcome);
        EXPECT_EQ(a[n].loop_count, b[n].loop_count);
        EXPECT_EQ(a[n].nodes, b[n].nodes);
        EXPECT_EQ(a[n].best_gain, b[n].best_gain);
        EXPECT_EQ(a[n].stats.gain_evaluations, b[n].stats.gain_evaluations);
        ASSERT_EQ(a[n].path.size(), 2u);
        ASSERT_EQ(b[n].path.size(), 2u);
        EXPECT_TRUE(a[n].path[1] == b[n].path[1]);
        // The first edge: from the root, at most extension_range, in the plane.
        EXPECT_NEAR(a[n].path[1][2], 1.2, 1e-12);
        EXPECT_LE((a[n].path[1].head<2>() - a[n].path[0].head<2>()).norm(), 1.0 + 1e-9);
        EXPECT_GE(a[n].nodes, 15);
        EXPECT_GT(a[n].best_gain, 0.0);
        differs = differs || !(c[n].path.size() == 2 && c[n].path[1] == a[n].path[1]);
    }
    EXPECT_TRUE(differs);  // another seed, another tree
    // The second cycle re-inserts the remembered branch.
    EXPECT_GT(a[1].stats.memory_offered + a[2].stats.memory_offered, 0);
}

TEST(NbvpPlanner, NoGainForMoreThanTheCutoffEndsTheExploration) {
    // Everything within the gain range of the box is known free.
    HelixOccupancy g;
    setFreeBox(g, -35, 34, -35, 34, 0, 24);
    nbvInspection::Params p = platformParams(1.0);
    p.minX_ = -2.0;
    p.maxX_ = 2.0;
    p.minY_ = -2.0;
    p.maxY_ = 2.0;
    p.minZ_ = 0.0;
    p.maxZ_ = 2.5;
    nbvInspection::Planner planner(p);
    const HelixNbvpMap map(g);
    TestRandom random(1);
    const nbvInspection::StateVec root(0.0, 0.0, 1.2, 0.0);
    const nbvInspection::PlanResult done = planner.plan(map, random, root);
    EXPECT_EQ(done.outcome, nbvInspection::PlanOutcome::NO_GAIN_DONE);
    EXPECT_EQ(done.nodes, 201);  // the first count above cuttoffIterations
    EXPECT_TRUE(done.path.empty());
    EXPECT_TRUE(planner.finished());
    const nbvInspection::PlanResult after = planner.plan(map, random, root);
    EXPECT_EQ(after.outcome, nbvInspection::PlanOutcome::FINISHED);
    EXPECT_TRUE(after.path.empty());
}

TEST(NbvpPlanner, TooManyFailedIterationsGoBackToThePreviousPoint) {
    // Unknown all around a root in a closed cell: every edge is refused.
    HelixOccupancy closed;
    setFree(closed, 0, 0, 12);
    const HelixNbvpMap closed_map(closed);
    {
        nbvInspection::Planner planner(loopParams());
        TestRandom random(2);
        const nbvInspection::PlanResult r =
            planner.plan(closed_map, random, nbvInspection::StateVec(0.05, 0.05, 1.2, 0.0));
        EXPECT_EQ(r.outcome, nbvInspection::PlanOutcome::PATH_BACK_EMPTY);
        EXPECT_EQ(r.loop_count, 1001);  // the first count above 1000 (0 + 1)
        EXPECT_EQ(r.nodes, 0);
        EXPECT_EQ(r.stats.edges_free, 0);
        EXPECT_EQ(r.stats.edges_unknown, 1001);
        EXPECT_FALSE(planner.finished());
    }
    // After one edge from A, a closed map sends the robot back to A.
    const HelixOccupancy open = corridorSlab();
    const HelixNbvpMap open_map(open);
    nbvInspection::Planner planner(loopParams());
    TestRandom random(2);
    const nbvInspection::StateVec a(0.0, 0.0, 1.2, 0.5);
    const nbvInspection::PlanResult first = planner.plan(open_map, random, a);
    ASSERT_EQ(first.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    ASSERT_EQ(first.path.size(), 2u);
    const nbvInspection::StateVec b = first.path.back();
    const nbvInspection::PlanResult back = planner.plan(closed_map, random, b);
    EXPECT_EQ(back.outcome, nbvInspection::PlanOutcome::PATH_BACK);
    ASSERT_EQ(back.path.size(), 2u);
    EXPECT_TRUE(back.path[0] == b);
    EXPECT_TRUE(back.path[1] == a);
    // The history is used up.
    const nbvInspection::PlanResult again = planner.plan(closed_map, random, a);
    EXPECT_EQ(again.outcome, nbvInspection::PlanOutcome::PATH_BACK_EMPTY);
    EXPECT_FALSE(planner.finished());  // a temporary failure, not the end
}

TEST(NbvpPlanner, UndoLastPlanSetsTheHistoryBackAndForgetsARefusedBranch) {
    const HelixOccupancy open = corridorSlab();
    const HelixNbvpMap open_map(open);
    HelixOccupancy closed;
    setFree(closed, 0, 0, 12);
    const HelixNbvpMap closed_map(closed);
    nbvInspection::Planner planner(loopParams());
    TestRandom random(2);
    const nbvInspection::StateVec a(0.0, 0.0, 1.2, 0.5);
    const nbvInspection::PlanResult first = planner.plan(open_map, random, a);
    ASSERT_EQ(first.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    const nbvInspection::StateVec b = first.path.back();
    ASSERT_EQ(planner.tree().historySize(), 1u);
    // The second edge is planned from b (the remembered branch inserted
    // again) but the executor refuses it.
    const nbvInspection::PlanResult second = planner.plan(open_map, random, b);
    ASSERT_EQ(second.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    EXPECT_GT(second.stats.memory_offered, 0);
    EXPECT_EQ(planner.tree().historySize(), 2u);
    planner.undoLastPlan();
    // The history as before the refused plan; the branch is forgotten, so
    // the next tree from b inserts nothing of it again.
    EXPECT_EQ(planner.tree().historySize(), 1u);
    EXPECT_TRUE(planner.tree().bestBranchMemory().empty());
    // The path back goes to a, the point the robot left, not to b itself.
    const nbvInspection::PlanResult back = planner.plan(closed_map, random, b);
    ASSERT_EQ(back.outcome, nbvInspection::PlanOutcome::PATH_BACK);
    EXPECT_EQ(back.stats.memory_offered, 0);
    EXPECT_TRUE(back.path[1] == a);
    EXPECT_EQ(planner.tree().historySize(), 0u);
    // A refused path back keeps its previous point and the branch as it was.
    const nbvInspection::PlanResult edge = planner.plan(open_map, random, b);
    ASSERT_EQ(edge.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    const nbvInspection::StateVec c = edge.path.back();
    const nbvInspection::TreeMemory before_back = planner.tree().memory();
    ASSERT_EQ(before_back.history.size(), 1u);
    ASSERT_FALSE(before_back.branch.empty());
    const nbvInspection::PlanResult back_c = planner.plan(closed_map, random, c);
    ASSERT_EQ(back_c.outcome, nbvInspection::PlanOutcome::PATH_BACK);
    EXPECT_EQ(planner.tree().historySize(), 0u);
    planner.undoLastPlan();
    EXPECT_EQ(planner.tree().historySize(), 1u);
    ASSERT_EQ(planner.tree().bestBranchMemory().size(), before_back.branch.size());
    for (std::size_t n = 0; n < before_back.branch.size(); ++n) {
        EXPECT_TRUE(planner.tree().bestBranchMemory()[n] == before_back.branch[n]);
    }
}

TEST(NbvpPlanner, LaterTreesStartAtThePlannedEndOfTheLastEdge) {
    // exact_root (upstream rrt.cpp:401-411, :507): trees 1 and 2 at the pose
    // of the caller, later trees at the planned end of the last best edge,
    // which a path back does not change.
    const HelixOccupancy open = corridorSlab();
    const HelixNbvpMap open_map(open);
    HelixOccupancy closed;
    setFree(closed, 0, 0, 12);
    const HelixNbvpMap closed_map(closed);
    nbvInspection::Planner planner(loopParams());
    ASSERT_TRUE(planner.params().exact_root_);
    TestRandom random(2);
    const auto rootOf = [&]() { return nbvInspection::StateVec(planner.tree().nodes().front().state_); };
    const nbvInspection::StateVec off(0.07, -0.04, 0.0, 0.0);  // e.g. a snapped goal
    const nbvInspection::StateVec a(0.0, 0.0, 1.2, 0.5);
    const nbvInspection::PlanResult first = planner.plan(open_map, random, a);
    ASSERT_EQ(first.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    EXPECT_TRUE(rootOf() == a);
    const nbvInspection::StateVec b = first.path.back();
    EXPECT_TRUE(planner.tree().exactRoot() == b);
    // Tree 2: at the pose, 8 cm off the planned end b.
    const nbvInspection::PlanResult second = planner.plan(open_map, random, b + off);
    ASSERT_EQ(second.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    EXPECT_TRUE(rootOf() == b + off);
    ASSERT_TRUE(second.has_tree_root);
    EXPECT_TRUE(second.tree_root == b + off);
    const nbvInspection::StateVec c = second.path.back();
    // Tree 3: at the planned end c, not at the pose.
    const nbvInspection::PlanResult third = planner.plan(open_map, random, c + off);
    ASSERT_EQ(third.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    EXPECT_TRUE(rootOf() == c);
    EXPECT_TRUE(third.path.front() == c);
    const nbvInspection::StateVec d = third.path.back();
    // A path back starts at the pose and goes to the root of the last edge;
    // exact_root_ stays d.
    const nbvInspection::PlanResult back = planner.plan(closed_map, random, d + off);
    ASSERT_EQ(back.outcome, nbvInspection::PlanOutcome::PATH_BACK);
    EXPECT_TRUE(rootOf() == d);
    EXPECT_TRUE(back.path.front() == d + off);
    EXPECT_TRUE(back.path.back() == c);
    EXPECT_TRUE(planner.tree().exactRoot() == d);
    // The robot flew back to c: the next tree still starts at d, the point
    // it just left, and goes back further from c.
    const nbvInspection::PlanResult again = planner.plan(closed_map, random, c);
    ASSERT_EQ(again.outcome, nbvInspection::PlanOutcome::PATH_BACK);
    EXPECT_TRUE(rootOf() == d);
    EXPECT_TRUE(again.path.front() == c);
    EXPECT_TRUE(again.path.back() == b + off);
}

TEST(NbvpPlanner, ARefusedEdgeLeavesThePlannedRoot) {
    const HelixOccupancy open = corridorSlab();
    const HelixNbvpMap open_map(open);
    nbvInspection::Planner planner(loopParams());
    TestRandom random(5);
    const nbvInspection::StateVec a(0.0, 0.0, 1.2, 0.5);
    const nbvInspection::PlanResult first = planner.plan(open_map, random, a);
    ASSERT_EQ(first.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    const nbvInspection::StateVec b = first.path.back();
    const nbvInspection::PlanResult second = planner.plan(open_map, random, b);
    ASSERT_EQ(second.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    const nbvInspection::StateVec c = second.path.back();
    EXPECT_TRUE(planner.tree().exactRoot() == c);
    // The executor refuses the edge b -> c: the next tree starts at b again.
    planner.undoLastPlan();
    EXPECT_TRUE(planner.tree().exactRoot() == b);
    const nbvInspection::PlanResult third = planner.plan(open_map, random, b);
    ASSERT_EQ(third.outcome, nbvInspection::PlanOutcome::BEST_EDGE);
    EXPECT_TRUE(planner.tree().nodes().front().state_ == b);
    EXPECT_TRUE(third.path.front() == b);
}

TEST(NbvpPlanner, WithoutExactRootEveryTreeStartsAtThePose) {
    const HelixOccupancy open = corridorSlab();
    const HelixNbvpMap open_map(open);
    nbvInspection::Params p = loopParams();
    p.exact_root_ = false;
    nbvInspection::Planner planner(p);
    TestRandom random(2);
    const nbvInspection::StateVec off(0.07, -0.04, 0.0, 0.0);
    nbvInspection::StateVec pose(0.0, 0.0, 1.2, 0.5);
    for (int n = 0; n < 4; ++n) {
        const nbvInspection::PlanResult r = planner.plan(open_map, random, pose);
        ASSERT_EQ(r.outcome, nbvInspection::PlanOutcome::BEST_EDGE) << "tree " << n;
        EXPECT_TRUE(planner.tree().nodes().front().state_ == pose) << "tree " << n;
        pose = r.path.back() + off;
    }
}

TEST(NbvpPlanner, LimitBestEdgeVariantFliesTheBestEdgeAtTheLimit) {
    // A free flight layer, unknown above and below: the first edge is free
    // and has a gain. A factor 0 puts the limit after the first iteration.
    HelixOccupancy g;
    setFreeBox(g, -110, 109, -110, 109, 12, 12);
    const HelixNbvpMap map(g);
    nbvInspection::Params p = loopParams();
    p.maxFailedIterationsFactor_ = 0;
    const nbvInspection::StateVec root(0.05, 0.05, 1.2, 0.0);
    {  // upstream: the path back, empty here
        nbvInspection::Planner planner(p);
        TestRandom random(4);
        const nbvInspection::PlanResult r = planner.plan(map, random, root);
        EXPECT_EQ(r.outcome, nbvInspection::PlanOutcome::PATH_BACK_EMPTY);
        EXPECT_EQ(r.loop_count, 1);
        EXPECT_EQ(r.nodes, 1);
        EXPECT_GT(r.best_gain, 0.0);
        EXPECT_TRUE(r.path.empty());
    }
    p.limitBestEdge_ = true;
    {  // the variant: the best edge, remembered as after a full tree
        nbvInspection::Planner planner(p);
        TestRandom random(4);
        const nbvInspection::PlanResult r = planner.plan(map, random, root);
        EXPECT_EQ(r.outcome, nbvInspection::PlanOutcome::LIMIT_BEST_EDGE);
        EXPECT_TRUE(r.limit_hit);
        ASSERT_EQ(r.path.size(), 2u);
        EXPECT_TRUE(r.path[0] == root);
        EXPECT_EQ(planner.tree().historySize(), 1u);
    }
    {  // no gain at the limit: the path back as upstream
        HelixOccupancy closed;
        setFree(closed, 0, 0, 12);
        const HelixNbvpMap closed_map(closed);
        nbvInspection::Planner planner(p);
        TestRandom random(4);
        EXPECT_EQ(planner.plan(closed_map, random, root).outcome,
                  nbvInspection::PlanOutcome::PATH_BACK_EMPTY);
    }
}

TEST(NbvpPlanner, ZeroGainIsOnlyAnOffset) {
    // The root gain is zero_gain and gainFound() tests bestGain > zero_gain:
    // the same trees and goals for any zero_gain (upstream tree.hpp, rrt.cpp).
    const HelixOccupancy g = corridorSlab();
    const HelixNbvpMap map(g);
    const auto run = [&](double zero_gain) {
        nbvInspection::Params p = loopParams();
        p.zero_gain_ = zero_gain;
        nbvInspection::Planner planner(p);
        TestRandom random(3);
        std::vector<nbvInspection::PlanResult> out;
        nbvInspection::StateVec root(0.0, 0.0, 1.2, 0.3);
        for (int c = 0; c < 3; ++c) {
            out.push_back(planner.plan(map, random, root));
            if (out.back().path.size() >= 2) {
                root = out.back().path.back();
            }
        }
        return out;
    };
    const std::vector<nbvInspection::PlanResult> a = run(0.0);
    const std::vector<nbvInspection::PlanResult> b = run(0.5);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t n = 0; n < a.size(); ++n) {
        EXPECT_EQ(a[n].outcome, b[n].outcome);
        EXPECT_EQ(a[n].loop_count, b[n].loop_count);
        EXPECT_EQ(a[n].nodes, b[n].nodes);
        ASSERT_EQ(a[n].path.size(), b[n].path.size());
        for (std::size_t w = 0; w < a[n].path.size(); ++w) {
            EXPECT_TRUE(a[n].path[w] == b[n].path[w]);
        }
        EXPECT_NEAR(b[n].best_gain - a[n].best_gain, 0.5, 1e-9);
    }
}

TEST(NbvpPlanner, WholeBranchReturnsTheBranchToTheBestNode) {
    const HelixOccupancy g = corridorSlab();
    const HelixNbvpMap map(g);
    nbvInspection::Planner planner(loopParams());
    TestRandom random(8);
    const nbvInspection::StateVec root(0.0, 0.0, 1.2, 0.0);
    const nbvInspection::PlanResult r = planner.plan(map, random, root, true);
    ASSERT_EQ(r.outcome, nbvInspection::PlanOutcome::BEST_BRANCH);
    ASSERT_GE(r.path.size(), 2u);
    EXPECT_EQ(static_cast<int>(r.path.size()), r.best_depth + 1);
    EXPECT_TRUE(r.path.front() == root);
    for (std::size_t n = 1; n < r.path.size(); ++n) {
        EXPECT_LE((r.path[n].head<3>() - r.path[n - 1].head<3>()).norm(), 1.0 + 1e-9);
    }
    EXPECT_TRUE(planner.tree().bestBranchMemory().empty());
}

// =============================================================================
// Policy
// =============================================================================

TEST(NbvpPolicy, RegisteredWithItsParameters) {
    const std::vector<std::string> names = policyNames();
    EXPECT_NE(std::find(names.begin(), names.end(), "nbvp"), names.end());
    const SimConfig config = defaultSimConfig();
    PolicyOptions options;
    options.config = &config;
    std::string error;
    std::unique_ptr<Policy> policy = makePolicy("nbvp", options, &error);
    ASSERT_TRUE(policy) << error;
    EXPECT_EQ(policy->name(), "nbvp");
    const NbvpPolicy* nbvp = dynamic_cast<const NbvpPolicy*>(policy.get());
    ASSERT_NE(nbvp, nullptr);
    EXPECT_DOUBLE_EQ(nbvp->config().gain_range, 4.5);
    EXPECT_DOUBLE_EQ(nbvp->config().lambda, 0.5);
    EXPECT_DOUBLE_EQ(nbvp->config().extension_range, 1.0);
    EXPECT_DOUBLE_EQ(nbvp->config().bbx_z, 0.0);
    EXPECT_DOUBLE_EQ(nbvp->config().margin_xy, config.bounds_margin_xy);
    EXPECT_DOUBLE_EQ(nbvp->config().cam_pitch_deg, config.camera.mount_pitch_deg);

    options.params = {{"gain_range", "3.0"}, {"whole_branch", "true"}, {"cutoff_iterations", "50"}};
    policy = makePolicy("nbvp", options, &error);
    ASSERT_TRUE(policy) << error;
    nbvp = dynamic_cast<const NbvpPolicy*>(policy.get());
    EXPECT_DOUBLE_EQ(nbvp->config().gain_range, 3.0);
    EXPECT_TRUE(nbvp->config().whole_branch);
    EXPECT_EQ(nbvp->config().cutoff_iterations, 50);
    EXPECT_EQ(nbvp->config().empty_retries, 2000);
    EXPECT_FALSE(nbvp->config().limit_best_edge);
    EXPECT_TRUE(nbvp->config().exact_root);
    EXPECT_TRUE(nbvpParams(nbvp->config(), 0.0, 0.0).exact_root_);
    options.params = {{"empty_retries", "0"}, {"on_limit", "best_edge"}, {"exact_root", "false"}};
    policy = makePolicy("nbvp", options, &error);
    ASSERT_TRUE(policy) << error;
    nbvp = dynamic_cast<const NbvpPolicy*>(policy.get());
    EXPECT_EQ(nbvp->config().empty_retries, 0);
    EXPECT_TRUE(nbvp->config().limit_best_edge);
    EXPECT_FALSE(nbvp->config().exact_root);
    EXPECT_FALSE(nbvpParams(nbvp->config(), 0.0, 0.0).exact_root_);
    for (const auto& bad : std::vector<std::pair<std::string, std::string> >{
             {"gain_range", "-1"}, {"lambda", "x"}, {"initial_iterations", "1.5"},
             {"whole_branch", "yes"}, {"unknown_key", "1"}, {"bbx_z", "4"},
             {"empty_retries", "-1"}, {"on_limit", "random"}, {"exact_root", "maybe"}}) {
        options.params = {{bad.first, bad.second}};
        error.clear();
        EXPECT_FALSE(makePolicy("nbvp", options, &error)) << bad.first << "=" << bad.second;
        EXPECT_NE(error.find("nbvp"), std::string::npos);
    }
    // No free-space layer: no goal, and the cycle log says why.
    NbvpPolicy alone;
    PolicyInput input;
    SimRng rng(1);
    input.rng = &rng;
    EXPECT_TRUE(alone.plan(input).empty());
    EXPECT_NE(alone.cycleJson().find("\"outcome\": \"no_map\""), std::string::npos);
    EXPECT_NE(alone.cycleJson().find("no free-space layer"), std::string::npos);
    EXPECT_FALSE(static_cast<const Policy&>(alone).finished());
}

namespace {

/// The policy input of a test grid at the pose (x, y, yaw).
PolicyInput gridInput(PlannerLayers& layers, const HelixOccupancy& grid, SimRng& rng, double x,
                      double y, double yaw, int step) {
    layers.occupancy = &grid;
    PolicyInput input;
    input.extra = &layers;
    input.rng = &rng;
    input.pose.x = x;
    input.pose.y = y;
    input.pose.z = 1.2;
    input.pose.yaw = yaw;
    input.step = step;
    return input;
}

NbvpPolicyConfig testPolicyConfig() {
    NbvpPolicyConfig c;
    c.margin_xy = 10.0;
    c.gain_range = 1.5;
    return c;
}

}  // namespace

TEST(NbvpPolicy, EmptyPathBackIsRetriedThenLeftToTheExecutor) {
    // A closed cell: every tree fails, there is no previous point.
    HelixOccupancy closed;
    setFree(closed, 0, 0, 12);
    for (int retries : {4, 0}) {
        NbvpPolicyConfig c = testPolicyConfig();
        c.empty_retries = retries;
        NbvpPolicy policy(c);
        PlannerLayers layers;
        SimRng rng(7);
        const PolicyInput input = gridInput(layers, closed, rng, 0.05, 0.05, 0.0, 1);
        EXPECT_TRUE(policy.plan(input).empty());
        EXPECT_EQ(policy.lastTries(), retries + 1);
        EXPECT_EQ(policy.lastResult().outcome, nbvInspection::PlanOutcome::PATH_BACK_EMPTY);
        // Not the end of the mission: the executor's platform recovery follows.
        EXPECT_FALSE(static_cast<const Policy&>(policy).finished());
        EXPECT_NE(policy.cycleJson().find("\"tries\": " + std::to_string(retries + 1)),
                  std::string::npos);
        EXPECT_NE(policy.describeJson().find("\"empty_unfinished\": 1"), std::string::npos);
        EXPECT_NE(policy.describeJson().find("\"retries_total\": " + std::to_string(retries)),
                  std::string::npos);
    }
    // An open map: one call.
    const HelixOccupancy open = corridorSlab();
    NbvpPolicy policy(testPolicyConfig());
    PlannerLayers layers;
    SimRng rng(7);
    ASSERT_EQ(policy.plan(gridInput(layers, open, rng, 0.0, 0.0, 0.3, 1)).size(), 1u);
    EXPECT_EQ(policy.lastTries(), 1);
}

TEST(NbvpPolicy, FinishedOnlyAfterTheCutoff) {
    // Everything within the gain range of the box is known free: no gain.
    HelixOccupancy g;
    setFreeBox(g, -35, 34, -35, 34, 0, 24);
    NbvpPolicyConfig c = testPolicyConfig();
    c.margin_xy = 2.0;
    c.gain_range = 1.0;
    c.z_max = 2.5;
    NbvpPolicy policy(c);
    const Policy& base = policy;
    PlannerLayers layers;
    SimRng rng(1);
    EXPECT_FALSE(base.finished());
    EXPECT_TRUE(policy.plan(gridInput(layers, g, rng, 0.0, 0.0, 0.0, 1)).empty());
    EXPECT_EQ(policy.lastResult().outcome, nbvInspection::PlanOutcome::NO_GAIN_DONE);
    EXPECT_TRUE(base.finished());
    EXPECT_TRUE(policy.plan(gridInput(layers, g, rng, 0.0, 0.0, 0.0, 2)).empty());
    EXPECT_EQ(policy.lastResult().outcome, nbvInspection::PlanOutcome::FINISHED);
    EXPECT_EQ(policy.lastTries(), 1);
    EXPECT_NE(policy.describeJson().find("\"empty_unfinished\": 0"), std::string::npos);
}

TEST(NbvpPolicy, RefusedGoalDoesNotAdvanceTheHistory) {
    const HelixOccupancy open = corridorSlab();
    NbvpPolicy policy(testPolicyConfig());
    PlannerLayers layers;
    SimRng rng(7);
    const PolicyInput input = gridInput(layers, open, rng, 0.0, 0.0, 0.3, 1);
    ASSERT_EQ(policy.plan(input).size(), 1u);
    ASSERT_EQ(policy.planner()->tree().historySize(), 1u);
    const nbvInspection::StateVec tree_root = policy.lastResult().tree_root;
    EXPECT_FALSE(policy.planner()->tree().exactRoot() == tree_root);  // advanced to the goal
    CycleFeedback refused;
    refused.executed = -1;
    refused.num_goals = 1;
    refused.examined = {"stall"};
    policy.onCycle(refused);
    EXPECT_EQ(policy.planner()->tree().historySize(), 0u);
    EXPECT_TRUE(policy.planner()->tree().bestBranchMemory().empty());
    EXPECT_TRUE(policy.planner()->tree().exactRoot() == tree_root);  // set back
    EXPECT_NE(policy.cycleJson().find("\"undone\": true"), std::string::npos);
    EXPECT_NE(policy.cycleJson().find("\"tree_root\": {\"x\": 0.0000, \"y\": 0.0000, "
                                      "\"offset\": 0.0000}"),
              std::string::npos);
    EXPECT_NE(policy.describeJson().find("\"refused_undone\": 1"), std::string::npos);
    // An executed goal stays.
    ASSERT_EQ(policy.plan(input).size(), 1u);
    CycleFeedback flown;
    flown.executed = 0;
    flown.num_goals = 1;
    flown.examined = {""};
    policy.onCycle(flown);
    EXPECT_EQ(policy.planner()->tree().historySize(), 1u);
    EXPECT_NE(policy.cycleJson().find("\"undone\": false"), std::string::npos);
}

// =============================================================================
// One episode on the level_easy world
// =============================================================================

namespace {

std::string dataDir(const char* variable, const std::string& fallback) {
    const char* value = std::getenv(variable);
    if (value != nullptr && value[0] != '\0') {
        return value;
    }
    const char* home = std::getenv("HOME");
    return home != nullptr ? std::string(home) + "/" + fallback : fallback;
}

}  // namespace

TEST(NbvpEpisode, LeavesTheStartOnLevelEasy) {
    const std::string root = dataDir("HELIX_SIM_LEVELS_ROOT", "hesfm_runs/helix_sim/levels_root");
    const std::string cache =
        dataDir("HELIX_SIM_LEVELS_CACHE", "hesfm_runs/helix_sim/levels_cache");
    const std::string scan = "level_easy";
    if (!exists(cache + "/" + scan + "/nav.bin") || !exists(root + "/scans/" + scan)) {
        GTEST_SKIP() << "no " << scan << " under " << root << " and " << cache
                     << " (HELIX_SIM_LEVELS_ROOT, HELIX_SIM_LEVELS_CACHE)";
    }
    std::string error;
    SimConfig config;
    ASSERT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet_time.yaml"), config, &error))
        << error;
    // The start panorama ends at 11.2 s, a 1 m edge takes about 3.4 s.
    config.budget_time_s = 20.0;
    ASSERT_EQ(checkBudgetsAndClock(config), "");
    LayersConfig layers_config;
    ASSERT_TRUE(layersConfigFrom(config, layers_config, &error)) << error;

    StartSet starts;
    ASSERT_TRUE(readStartsYaml(cache + "/" + scan + "/starts.yaml", starts, &error)) << error;
    ASSERT_FALSE(starts.starts.empty());
    const StartPose& s0 = starts.starts.front();

    SceneLoadOptions load;
    load.scannet_root = root;
    load.scan = scan;
    Scene scene;
    ASSERT_TRUE(loadScanNetScene(load, scene, &error)) << error;
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    std::unique_ptr<SemanticModel> model = makeSemanticModel(config.semantic, &error, &scene);
    ASSERT_TRUE(model) << error;
    MapperSettings mapper;
    ASSERT_TRUE(loadMapperSettings(config.base_config_path, config.mapper_overrides,
                                   model->numClasses(), mapper, &error))
        << error;
    VoxelSet voxels;
    NavGrid grid;
    ASSERT_TRUE(readVoxels(cache + "/" + scan + "/voxels.bin", voxels, &error)) << error;
    ASSERT_TRUE(readNavGrid(cache + "/" + scan + "/nav.bin", grid, &error)) << error;

    ExecutorConfig exec = executorConfigFrom(config);
    exec.wall_clock_cap_s = 0.0;
    RobotPose start;
    start.x = s0.x;
    start.y = s0.y;
    start.z = exec.z_flight;
    start.yaw = s0.yaw;
    const Renderer renderer(scene, bvh, config.camera);
    const MapBounds bounds =
        startCentredBounds(Eigen::Vector3d(start.x, start.y, start.z), config.bounds_margin_xy,
                           config.bounds_z_min, config.bounds_z_max, mapper.config.map.resolution);
    Episode episode(config, mapper, scene, voxels, *model, bounds, 1);
    SimLayers layers(layers_config, episodeSeed(scan, s0.id, 1, "drift"), &scene);
    episode.addObserver(&layers);
    PolicyOptions options;
    options.config = &config;
    std::unique_ptr<Policy> policy = makePolicy("nbvp", options, &error);
    ASSERT_TRUE(policy) << error;
    Executor executor(exec, grid, episode, renderer, *policy,
                      SimRng(episodeSeed(scan, s0.id, 1, "policy")));
    executor.setPoseEstimator(&layers);
    executor.setPlanningLayers(&layers);
    const ExecutorStats stats = executor.run(start);

    EXPECT_GT(stats.goals_executed, 0);
    EXPECT_GT(stats.path_length, 0.9);
    double farthest = 0.0;
    for (const StepRecord& r : episode.steps()) {
        farthest = std::max(farthest, std::hypot(r.position.x() - start.x, r.position.y() - start.y));
    }
    EXPECT_GT(farthest, 0.9);
    int edges = 0;
    for (const CycleRecord& c : executor.cycles()) {
        edges += c.policy_json.find("\"outcome\": \"best_edge\"") != std::string::npos ? 1 : 0;
    }
    EXPECT_GT(edges, 0);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
