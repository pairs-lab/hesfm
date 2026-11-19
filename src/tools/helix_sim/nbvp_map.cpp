/**
 * @file nbvp_map.cpp
 * @brief The NBVP map over hesfm::HelixOccupancy (see nbvp_map.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/nbvp_map.h"

#include <cmath>

namespace helix_sim {

using nbvInspection::CellStatus;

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
    return statusOf(occupancy_.keyOf(point));
}

std::vector<hesfm::HelixVoxelKey> HelixNbvpMap::rayKeys(const Eigen::Vector3d& start,
                                                        const Eigen::Vector3d& end) const {
    std::vector<hesfm::HelixVoxelKey> keys;
    hesfm::helixTraverseVoxels(start, end, occupancy_.resolution(),
                               [&](const hesfm::HelixVoxelKey& key, double) {
                                   keys.push_back(key);
                                   return true;
                               });
    if (!keys.empty()) {
        keys.pop_back();  // the end voxel (also the only one when start and end share it)
    }
    return keys;
}

CellStatus HelixNbvpMap::getLineStatus(const Eigen::Vector3d& start,
                                       const Eigen::Vector3d& end) const {
    // The traversal visits the end voxel once, last: every other key is on
    // the octomap ray. The walk stops at the first voxel that is not free.
    const hesfm::HelixVoxelKey end_key = occupancy_.keyOf(end);
    CellStatus result = CellStatus::kFree;
    hesfm::helixTraverseVoxels(start, end, occupancy_.resolution(),
                               [&](const hesfm::HelixVoxelKey& key, double) {
                                   if (key == end_key) {
                                       return false;
                                   }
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
    const hesfm::HelixVoxelKey end_key = occupancy_.keyOf(voxel_to_test);
    CellStatus result = CellStatus::kFree;
    hesfm::helixTraverseVoxels(view_point, voxel_to_test, occupancy_.resolution(),
                               [&](const hesfm::HelixVoxelKey& key, double) {
                                   if (key == end_key) {
                                       return false;  // the tested voxel ends the ray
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
