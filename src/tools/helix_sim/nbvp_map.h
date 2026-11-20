/**
 * @file nbvp_map.h
 * @brief The map of the NBVP port (nbvp/nbvp_planner.h) over the free-space
 *        layer of the simulator, hesfm::HelixOccupancy, without a copy.
 * @author Anonymous Authors
 * @date 2026
 *
 * The planner was written against volumetric_mapping::OctomapManager. This
 * adapter answers its queries as OctomapWorld would on our 0.1 m grid
 * (origin 0, the voxel lattice of octomap), with octomap's keying:
 *
 *   status      OctomapWorld::getCellStatusPoint / getCellProbabilityPoint:
 *               octree_->search(x, y, z), the key floor(c * (1 / r)) of each
 *               coordinate in double; never touched = unknown.
 *   ray keys    OcTreeBaseImpl::computeRayKeys(start, end), transcribed: the
 *               points are cast to float (point3d), keyed floor(c * (1 / r)),
 *               and walked in octomap's DDA (float direction and length,
 *               double crossing distances, an early stop once the crossing
 *               distance passes the length); the start voxel is on the ray,
 *               the end voxel is not, and start and end in one voxel give an
 *               empty ray. It is not HelixOccupancy::castRay, which stops at
 *               the first unknown voxel.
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
 * Zurich) and octomap's OcTreeBaseImpl (commit 17c3faf, BSD-3-Clause, K. M.
 * Wurm and A. Hornung); see nbvp/NOTICE for the notices.
 *
 * Keying on voxel faces. The simulator carves the free-space layer with its
 * own key floor(c / r) (HelixOccupancy::keyOf); the queries here use
 * octomap's floor(c * (1 / r)). The two differ only for a coordinate on a
 * voxel face, but on this platform such coordinates are systematic, and the
 * queries follow octomap there:
 *   - the flight plane z = 1.2 m: 10 * 1.2 = 12 (also 10 * float(1.2)), so
 *     every box line check and every gain visibility ray starts in the layer
 *     k = 12, [1.2, 1.3), as in octomap; the simulator itself puts the sensor
 *     at z = 1.2 into k = 11 (1.2 / 0.1 = 11.999999999999998);
 *   - the z lattice of the gain starts at the box floor z = 0 (the range
 *     4.5 m reaches below it) and adds 0.1 per step: its 40 values read the
 *     layers 0 .. 39 except that 7 and 9 are read twice and 8 and 11 never,
 *     as octomap's search() reads them (floor(z / r) would read 5 twice and
 *     12 never).
 * Pinned in test/test_helix_nbvp.cpp (NbvpKeying, NbvpRays).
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

    /// octomap's key of a point in double (OcTree::search(x, y, z)).
    hesfm::HelixVoxelKey searchKey(const Eigen::Vector3d& point) const;
    /// octomap's key of a point cast to float (coordToKey(point3d)).
    hesfm::HelixVoxelKey pointKey(const Eigen::Vector3d& point) const;

    nbvInspection::CellStatus statusOf(const hesfm::HelixVoxelKey& key) const;
    const hesfm::HelixOccupancy& occupancy() const { return occupancy_; }

private:
    const hesfm::HelixOccupancy& occupancy_;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NBVP_MAP_H
