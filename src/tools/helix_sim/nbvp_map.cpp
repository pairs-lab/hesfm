/**
 * @file nbvp_map.cpp
 * @brief The NBVP map over hesfm::HelixOccupancy (see nbvp_map.h).
 * @author Anonymous Authors
 * @date 2026
 *
 * octomapRay() below transcribes OcTreeBaseImpl::computeRayKeys of octomap
 * (https://github.com/OctoMap/octomap, commit 17c3faf, BSD-3-Clause,
 * Copyright (c) 2009-2013 K. M. Wurm and A. Hornung, University of Freiburg;
 * the license text is in nbvp/NOTICE). This file is compiled with
 * -ffp-contract=off (CMakeLists.txt) so that its float and double operations
 * are those of the source, without fused multiply-adds.
 */

#include "helix_sim/nbvp_map.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace helix_sim {

using nbvInspection::CellStatus;

namespace {

/// octomap's key of one coordinate at the finest depth, without the offset
/// tree_max_val: floor(resolution_factor * coordinate), resolution_factor =
/// 1. / resolution (OcTreeBaseImpl::coordToKey, coordToKeyChecked).
inline int octomapKey(double coordinate, double resolution_factor) {
    return static_cast<int>(std::floor(resolution_factor * coordinate));
}

/// OcTreeBaseImpl::computeRayKeys(origin, end) on a grid with origin 0. The
/// two points are converted to octomap::point3d (float), as
/// pointEigenToOctomap does. visit(key) gets the keys of the ray in order:
/// the start voxel, then every voxel crossed before the end voxel (which is
/// not on the ray); one voxel gives no key. A false return stops the walk.
template <typename Visitor>
void octomapRay(const Eigen::Vector3d& start, const Eigen::Vector3d& end_point,
                double resolution, Visitor&& visit) {
    const float origin[3] = {static_cast<float>(start.x()), static_cast<float>(start.y()),
                             static_cast<float>(start.z())};
    const float end[3] = {static_cast<float>(end_point.x()), static_cast<float>(end_point.y()),
                          static_cast<float>(end_point.z())};
    const double resolution_factor = 1. / resolution;
    int key_origin[3];
    int key_end[3];
    for (int i = 0; i < 3; ++i) {
        key_origin[i] = octomapKey(origin[i], resolution_factor);
        key_end[i] = octomapKey(end[i], resolution_factor);
    }
    const auto isEnd = [&](const int key[3]) {
        return key[0] == key_end[0] && key[1] == key_end[1] && key[2] == key_end[2];
    };
    const auto toKey = [](const int key[3]) {
        hesfm::HelixVoxelKey k;
        k.x = key[0];
        k.y = key[1];
        k.z = key[2];
        return k;
    };
    if (isEnd(key_origin)) {
        return;  // same tree cell, we're done.
    }
    if (!visit(toKey(key_origin))) {
        return;
    }

    // Initialization phase
    float direction[3] = {end[0] - origin[0], end[1] - origin[1], end[2] - origin[2]};
    // point3d::norm(): sqrt of the float sum of squares, then the float cast.
    const float norm_sq = direction[0] * direction[0] + direction[1] * direction[1] +
                          direction[2] * direction[2];
    const float length = static_cast<float>(std::sqrt(static_cast<double>(norm_sq)));
    for (int i = 0; i < 3; ++i) {
        direction[i] /= length;  // normalize vector
    }

    int step[3];
    double tMax[3];
    double tDelta[3];
    int current_key[3] = {key_origin[0], key_origin[1], key_origin[2]};
    for (int i = 0; i < 3; ++i) {
        // compute step direction
        if (direction[i] > 0.0) {
            step[i] = 1;
        } else if (direction[i] < 0.0) {
            step[i] = -1;
        } else {
            step[i] = 0;
        }
        // compute tMax, tDelta
        if (step[i] != 0) {
            // corner point of voxel (in direction of ray); keyToCoord is the
            // voxel centre (key + 0.5) * resolution
            double voxelBorder = (static_cast<double>(current_key[i]) + 0.5) * resolution;
            voxelBorder += static_cast<float>(step[i] * resolution * 0.5);
            tMax[i] = (voxelBorder - origin[i]) / direction[i];
            tDelta[i] = resolution / std::fabs(direction[i]);
        } else {
            tMax[i] = std::numeric_limits<double>::max();
            tDelta[i] = std::numeric_limits<double>::max();
        }
    }

    // Incremental phase
    while (true) {
        int dim;
        // find minimum tMax:
        if (tMax[0] < tMax[1]) {
            dim = tMax[0] < tMax[2] ? 0 : 2;
        } else {
            dim = tMax[1] < tMax[2] ? 1 : 2;
        }
        // advance in direction "dim"
        current_key[dim] += step[dim];
        tMax[dim] += tDelta[dim];
        // reached endpoint, key equv?
        if (isEnd(current_key)) {
            return;
        }
        // reached endpoint world coords? (the crossing distance passed the
        // length: accumulated rounding missed the end voxel)
        const double dist_from_origin = std::min(std::min(tMax[0], tMax[1]), tMax[2]);
        if (dist_from_origin > length) {
            return;
        }
        // continue to add freespace cells
        if (!visit(toKey(current_key))) {
            return;
        }
    }
}

}  // namespace

hesfm::HelixVoxelKey HelixNbvpMap::searchKey(const Eigen::Vector3d& point) const {
    // OcTree::search(double x, double y, double z): coordToKeyChecked in double.
    const double resolution_factor = 1. / occupancy_.resolution();
    hesfm::HelixVoxelKey key;
    key.x = octomapKey(point.x(), resolution_factor);
    key.y = octomapKey(point.y(), resolution_factor);
    key.z = octomapKey(point.z(), resolution_factor);
    return key;
}

hesfm::HelixVoxelKey HelixNbvpMap::pointKey(const Eigen::Vector3d& point) const {
    // coordToKey(pointEigenToOctomap(point)): the float point, then double.
    const double resolution_factor = 1. / occupancy_.resolution();
    hesfm::HelixVoxelKey key;
    key.x = octomapKey(static_cast<float>(point.x()), resolution_factor);
    key.y = octomapKey(static_cast<float>(point.y()), resolution_factor);
    key.z = octomapKey(static_cast<float>(point.z()), resolution_factor);
    return key;
}

CellStatus HelixNbvpMap::statusOf(const hesfm::HelixVoxelKey& key) const {
    switch (occupancy_.state(key)) {
        case hesfm::HelixOccState::FREE:
            return CellStatus::kFree;
        case hesfm::HelixOccState::OCCUPIED:
            return CellStatus::kOccupied;
        case hesfm::HelixOccState::UNKNOWN:
            break;
    }
    return CellStatus::kUnknown;
}

CellStatus HelixNbvpMap::getCellStatusPoint(const Eigen::Vector3d& point) const {
    // OctomapWorld::getCellStatusPoint and getCellProbabilityPoint (the gain
    // calls the latter): octree_->search(point.x(), point.y(), point.z()).
    return statusOf(searchKey(point));
}

std::vector<hesfm::HelixVoxelKey> HelixNbvpMap::rayKeys(const Eigen::Vector3d& start,
                                                        const Eigen::Vector3d& end) const {
    std::vector<hesfm::HelixVoxelKey> keys;
    octomapRay(start, end, occupancy_.resolution(), [&](const hesfm::HelixVoxelKey& key) {
        keys.push_back(key);
        return true;
    });
    return keys;
}

CellStatus HelixNbvpMap::getLineStatus(const Eigen::Vector3d& start,
                                       const Eigen::Vector3d& end) const {
    // OctomapWorld::getLineStatus: the first voxel of the ray that is not
    // free decides.
    CellStatus result = CellStatus::kFree;
    octomapRay(start, end, occupancy_.resolution(), [&](const hesfm::HelixVoxelKey& key) {
        const CellStatus s = statusOf(key);
        if (s != CellStatus::kFree) {
            result = s;
            return false;
        }
        return true;
    });
    return result;
}

CellStatus HelixNbvpMap::getVisibility(const Eigen::Vector3d& view_point,
                                       const Eigen::Vector3d& voxel_to_test,
                                       bool stop_at_unknown_cell) const {
    // OctomapWorld::getVisibility: every voxel of the ray except the tested
    // one (coordToKey of the float point; it is the end voxel, never on the
    // ray, so the test only mirrors the original).
    const hesfm::HelixVoxelKey voxel_to_test_key = pointKey(voxel_to_test);
    CellStatus result = CellStatus::kFree;
    octomapRay(view_point, voxel_to_test, occupancy_.resolution(),
               [&](const hesfm::HelixVoxelKey& key) {
                   if (key == voxel_to_test_key) {
                       return true;
                   }
                   const CellStatus s = statusOf(key);
                   if (s == CellStatus::kUnknown) {
                       if (stop_at_unknown_cell) {
                           result = CellStatus::kUnknown;
                           return false;
                       }
                   } else if (s == CellStatus::kOccupied) {
                       result = CellStatus::kOccupied;
                       return false;
                   }
                   return true;
               });
    return result;
}

namespace {

/// The step of the box lattice on one axis (OctomapWorld::getLineStatusBoundingBox).
double boxStep(double size, double resolution) {
    const double epsilon = 0.001;  // Small offset
    double disc = size / std::ceil((size + epsilon) / resolution);
    if (disc <= 0.0) {
        disc = 1.0;  // Ensure that resolution is not infinit
    }
    return disc;
}

}  // namespace

std::vector<Eigen::Vector3d> HelixNbvpMap::boxOffsets(const Eigen::Vector3d& bounding_box_size) const {
    const double resolution = occupancy_.resolution();
    const double x_disc = boxStep(bounding_box_size.x(), resolution);
    const double y_disc = boxStep(bounding_box_size.y(), resolution);
    const double z_disc = boxStep(bounding_box_size.z(), resolution);
    const Eigen::Vector3d half = bounding_box_size * 0.5;
    std::vector<Eigen::Vector3d> offsets;
    for (double x = -half.x(); x <= half.x(); x += x_disc) {
        for (double y = -half.y(); y <= half.y(); y += y_disc) {
            for (double z = -half.z(); z <= half.z(); z += z_disc) {
                offsets.emplace_back(x, y, z);
            }
        }
    }
    return offsets;
}

CellStatus HelixNbvpMap::getLineStatusBoundingBox(const Eigen::Vector3d& start,
                                                  const Eigen::Vector3d& end,
                                                  const Eigen::Vector3d& bounding_box_size) const {
    // Same loop (and the same floating-point accumulation) as the original.
    const double resolution = occupancy_.resolution();
    const double x_disc = boxStep(bounding_box_size.x(), resolution);
    const double y_disc = boxStep(bounding_box_size.y(), resolution);
    const double z_disc = boxStep(bounding_box_size.z(), resolution);
    const Eigen::Vector3d half = bounding_box_size * 0.5;
    for (double x = -half.x(); x <= half.x(); x += x_disc) {
        for (double y = -half.y(); y <= half.y(); y += y_disc) {
            for (double z = -half.z(); z <= half.z(); z += z_disc) {
                const Eigen::Vector3d offset(x, y, z);
                const CellStatus ret = getLineStatus(start + offset, end + offset);
                if (ret != CellStatus::kFree) {
                    return ret;
                }
            }
        }
    }
    return CellStatus::kFree;
}

}  // namespace helix_sim
