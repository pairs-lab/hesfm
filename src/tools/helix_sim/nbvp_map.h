/**
 * @file nbvp_map.h
 * @brief The map of the NBVP port (nbvp/nbvp_planner.h) over the free-space
 *        layer of the simulator, hesfm::HelixOccupancy, without a copy.
 * @author Anonymous Authors
 * @date 2026
 *
 * The planner was written against volumetric_mapping::OctomapManager. This
 * adapter gives the same answers on our 0.1 m grid (origin 0, the keying of
 * octomap too):
 *
 *   status      state(keyOf(p)): never touched = unknown.
 *   ray keys    octomap's computeRayKeys(start, end): the voxels the segment
 *               crosses, the start voxel included and the end voxel left out;
 *               start and end in one voxel give an empty ray. Here: the exact
 *               traversal helixTraverseVoxels() without its last key (it
 *               always ends in the end voxel). It is not
 *               HelixOccupancy::castRay, which stops at the first unknown
 *               voxel.
 *   lineStatus  OctomapWorld::getLineStatus: the first voxel of the ray that
 *               is not free decides (unknown or occupied); none: free.
 *   visibility  OctomapWorld::getVisibility(view, voxel, stop_at_unknown):
 *               occupied if a voxel of the ray (the tested voxel left out) is
 *               occupied; an unknown voxel is transparent unless
 *               stop_at_unknown (the planner passes false).
 *   lineStatusBox  OctomapWorld::getLineStatusBoundingBox: lineStatus of the
 *               segment shifted by every offset of a lattice over the box,
 *               step b / ceil((b + 0.001) / resolution) per axis (1 when that
 *               is 0), from -b/2 while <= b/2 by repeated addition, as the
 *               original loop does; the first offset that is not free decides.
 *
 * The rules follow octomap_world of https://github.com/ethz-asl/volumetric_mapping
 * (commit f4f7ba5, BSD-3-Clause, Copyright (c) 2015 Helen Oleynikova, ETH
 * Zurich) and octomap's OcTreeBaseImpl::computeRayKeys (BSD-3-Clause, K. M.
 * Wurm and A. Hornung); the code is our own (see nbvp/NOTICE for the
 * notices). Two differences: octomap walks the ray in single precision and
 * accumulates the crossing distances, this walk is double precision and
 * driven by the integer end key; and octomap's key of a coordinate is
 * floor(c * (1 / r)), ours floor(c / r). They can differ only for a point
 * within rounding of a voxel face.
 */

#ifndef HESFM_HELIX_SIM_NBVP_MAP_H
#define HESFM_HELIX_SIM_NBVP_MAP_H

#include "helix_sim/nbvp/nbvp_planner.h"

#include "hesfm/helix_occupancy.h"

#include <vector>

namespace helix_sim {

class HelixNbvpMap : public nbvInspection::MapInterface {
public:
    /// `occupancy` must outlive the adapter (not copied).
    explicit HelixNbvpMap(const hesfm::HelixOccupancy& occupancy) : occupancy_(occupancy) {}

    double getResolution() const override { return occupancy_.resolution(); }
    nbvInspection::CellStatus getCellStatusPoint(const Eigen::Vector3d& point) const override;
    nbvInspection::CellStatus getLineStatusBoundingBox(
        const Eigen::Vector3d& start, const Eigen::Vector3d& end,
        const Eigen::Vector3d& bounding_box_size) const override;
    nbvInspection::CellStatus getVisibility(const Eigen::Vector3d& view_point,
                                            const Eigen::Vector3d& voxel_to_test,
                                            bool stop_at_unknown_cell) const override;

    nbvInspection::CellStatus getLineStatus(const Eigen::Vector3d& start,
                                            const Eigen::Vector3d& end) const;
    /// The keys of octomap's computeRayKeys(start, end) (see the file header).
    std::vector<hesfm::HelixVoxelKey> rayKeys(const Eigen::Vector3d& start,
                                              const Eigen::Vector3d& end) const;
    /// The offsets lineStatusBox visits for a box, in visiting order.
    std::vector<Eigen::Vector3d> boxOffsets(const Eigen::Vector3d& bounding_box_size) const;

    nbvInspection::CellStatus statusOf(const hesfm::HelixVoxelKey& key) const;
    const hesfm::HelixOccupancy& occupancy() const { return occupancy_; }

private:
    const hesfm::HelixOccupancy& occupancy_;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NBVP_MAP_H
