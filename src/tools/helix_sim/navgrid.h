/**
 * @file navgrid.h
 * @brief 2D navigable grid of the HELIX teleport simulator: binary grid
 *        operations, the oracle path planner and the snap helper.
 * @author Anonymous Authors
 * @date 2026
 *
 * The grid lies on the global voxel lattice of the axis-aligned frame: cell
 * (i, j) covers [(ix0 + i) r, (ix0 + i + 1) r) x [(iy0 + j) r, (iy0 + j + 1) r).
 * All per-cell arrays are row-major, index = j * nx + i.
 *
 * Path planner: 8-connected A* (a diagonal move needs both orthogonal
 * neighbours free, so paths never cut a corner and reachability equals
 * 4-connectivity), then greedy line-of-sight smoothing.
 */

#ifndef HESFM_HELIX_SIM_NAVGRID_H
#define HESFM_HELIX_SIM_NAVGRID_H

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Binary grid operations (row-major masks, 0 = false, non-zero = true)
// =============================================================================

using Mask = std::vector<uint8_t>;

/// `iterations` dilations with the 4-neighbour cross.
Mask binaryDilate4(const Mask& mask, int nx, int ny, int iterations);

/// `iterations` erosions with the 4-neighbour cross. Outside the grid is false.
Mask binaryErode4(const Mask& mask, int nx, int ny, int iterations);

/// Closing: `iterations` dilations followed by `iterations` erosions.
Mask binaryClose4(const Mask& mask, int nx, int ny, int iterations);

/// Fill every false region that is not 4-connected to the grid border.
Mask fillHoles4(const Mask& mask, int nx, int ny);

/// Exact Euclidean distance transform: for every cell the distance, in cells,
/// between its centre and the centre of the nearest true cell (0 on true
/// cells). kNoObstacleDistance everywhere if no cell is true.
std::vector<float> distanceTransform(const Mask& mask, int nx, int ny);
constexpr float kNoObstacleDistance = 1.0e9f;

/// 4-connected components of the true cells. labels: 0 = false cell, 1..n in
/// raster order of each component's first cell. Returns n; sizes[k] is the
/// cell count of component k + 1.
int labelComponents4(const Mask& mask, int nx, int ny, std::vector<int32_t>& labels,
                     std::vector<int>& sizes);

// =============================================================================
// Navigable grid
// =============================================================================

struct NavGrid {
    int nx = 0;
    int ny = 0;
    int ix0 = 0;               ///< lattice index of cell column 0
    int iy0 = 0;               ///< lattice index of cell row 0
    double resolution = 0.05;  ///< [m]
    double z_flight = 1.2;     ///< [m] height the mask is valid for
    double clearance = 0.3;    ///< [m] minimum distance to flight-band geometry

    Mask navigable;            ///< the mask every planner moves in
    Mask footprint;            ///< closed, hole-filled floor footprint
    Mask occupied;             ///< geometry inside the flight band
    std::vector<float> distance;  ///< [m] to the nearest occupied cell centre

    void resize(int nx_cells, int ny_cells);

    int numCells() const { return nx * ny; }
    int index(int i, int j) const { return j * nx + i; }
    bool inside(int i, int j) const { return i >= 0 && j >= 0 && i < nx && j < ny; }

    /// Cell containing a world point. Returns false outside the grid.
    bool cellOf(double x, double y, int& i, int& j) const;
    bool cellOf(const Eigen::Vector2d& p, int& i, int& j) const { return cellOf(p.x(), p.y(), i, j); }

    Eigen::Vector2d centre(int i, int j) const {
        return Eigen::Vector2d((ix0 + i + 0.5) * resolution, (iy0 + j + 0.5) * resolution);
    }
    Eigen::Vector2d centre(int cell) const { return centre(cell % nx, cell / nx); }

    bool isNavigable(int i, int j) const { return inside(i, j) && navigable[index(i, j)] != 0; }
    bool isNavigableAt(double x, double y) const;
    bool isNavigableAt(const Eigen::Vector2d& p) const { return isNavigableAt(p.x(), p.y()); }

    int numNavigable() const;
    double navigableArea() const { return numNavigable() * resolution * resolution; }
};

// =============================================================================
// Path planning
// =============================================================================

struct PathResult {
    bool found = false;
    /// Start point, intermediate cell centres, goal point (world xy).
    std::vector<Eigen::Vector2d> waypoints;
    double length = 0.0;       ///< [m] polyline length of `waypoints`
    std::vector<int> cells;    ///< raw A* cell chain, start to goal
    double raw_length = 0.0;   ///< [m] length before smoothing
    int expanded = 0;          ///< A* nodes expanded
};

/// Polyline length.
double pathLength(const std::vector<Eigen::Vector2d>& waypoints);

/// True when every cell touched by the segment a-b is navigable. A segment
/// through a cell corner also needs both cells beside the corner.
bool lineOfSight(const NavGrid& grid, const Eigen::Vector2d& a, const Eigen::Vector2d& b);

/// A* between two world points, both inside navigable cells. `found` is false
/// when an end point is not navigable or the goal is unreachable.
PathResult planPath(const NavGrid& grid, const Eigen::Vector2d& start, const Eigen::Vector2d& goal,
                    bool smooth);
inline PathResult planPath(const NavGrid& grid, const Eigen::Vector2d& start,
                           const Eigen::Vector2d& goal) {
    return planPath(grid, start, goal, true);
}

/// Nearest navigable position within `radius` of p. p itself when its cell is
/// navigable, else the centre of the nearest navigable cell (ties: lowest cell
/// index). Returns false when there is none.
bool snapToNavigable(const NavGrid& grid, const Eigen::Vector2d& p, double radius,
                     Eigen::Vector2d& snapped);

// =============================================================================
// Cache file (nav.bin)
// =============================================================================

bool writeNavGrid(const std::string& path, const NavGrid& grid, std::string* error = nullptr);
bool readNavGrid(const std::string& path, NavGrid& grid, std::string* error = nullptr);

/// 8-bit picture for eyeballing: 0 outside, 80 footprint, 160 occupied band,
/// 255 navigable. Row 0 of the picture is the highest y.
bool writeNavPgm(const std::string& path, const NavGrid& grid, std::string* error = nullptr);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NAVGRID_H
