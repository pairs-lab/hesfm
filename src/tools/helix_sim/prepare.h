/**
 * @file prepare.h
 * @brief Per-scan ground truth of the HELIX teleport simulator ("prepare" mode).
 * @author Anonymous Authors
 * @date 2026
 *
 * Everything here is derived from the labelled mesh and the real camera
 * trajectory, once per scan, and cached:
 *   - V_gt: surface voxels with a majority sun37 label and a consistency flag
 *   - the navigable mask at the flight height (navgrid.h)
 *   - V_obs: the V_gt voxels a noise-free camera can hit from the navigable
 *     mask (the coverage denominator)
 *   - the frozen start poses
 *   - the per-instance ground truth
 *
 * Voxel (ix, iy, iz) covers [ix r, (ix + 1) r) x ... in the axis-aligned
 * frame, the same lattice as the map and the navigable grid.
 */

#ifndef HESFM_HELIX_SIM_PREPARE_H
#define HESFM_HELIX_SIM_PREPARE_H

#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/scene.h"

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace helix_sim {

// =============================================================================
// Configuration
// =============================================================================

struct PrepareConfig {
    double resolution = 0.05;          ///< [m] voxel and nav-grid size
    double sample_spacing = 0.01;      ///< [m] surface samples: one per spacing^2 of area
    double consistency = 0.9;          ///< share one label needs for a consistent voxel
    double z_flight = 1.2;             ///< [m]
    double clearance = 0.3;            ///< [m] in xy and half-height of the flight band
    double floor_max_z = 0.8;          ///< [m] geometry below this makes the footprint
    int closing_iterations = 4;        ///< footprint closing, 4-neighbour cross
    double grid_margin = 0.5;          ///< [m] padding of the grid around the mesh
    double viewpoint_spacing = 0.25;   ///< [m] observable-set viewpoint grid
    int num_yaws = 8;                  ///< observable-set headings per viewpoint
    int num_starts = 5;
    double min_start_separation = 1.0; ///< [m]
    uint64_t seed = 20261113;          ///< base seed; mixed with the scan name
    CameraModel camera;
};

/// Base seed mixed with the scan name (FNV-1a), so every scan has its own stream.
uint64_t scanSeed(uint64_t base_seed, const std::string& scan);

// =============================================================================
// Surface samples and ground-truth voxels
// =============================================================================

struct SurfaceSample {
    Eigen::Vector3f position;
    uint8_t label;  ///< sun37 of the dominant vertex, 255 = ignore
};

/// Area-weighted samples: ceil(area / spacing^2) (at least 1) uniform points
/// per triangle, each from a generator keyed by (seed, triangle id).
void sampleSurface(const Scene& scene, double spacing, uint64_t seed,
                   std::vector<SurfaceSample>& samples);

constexpr uint8_t kVoxelConsistent = 1;       ///< one label holds >= consistency of the samples
constexpr uint8_t kVoxelObservable = 2;       ///< in V_obs
constexpr uint8_t kVoxelObservableFront = 4;  ///< in V_obs through a front-face hit

struct GtVoxel {
    int32_t ix = 0;
    int32_t iy = 0;
    int32_t iz = 0;
    uint8_t label = kIgnoreLabel;  ///< majority sun37, 255 = ignore
    uint8_t flags = 0;
    uint16_t num_samples = 0;      ///< saturates at 65535

    bool consistent() const { return (flags & kVoxelConsistent) != 0; }
    bool observable() const { return (flags & kVoxelObservable) != 0; }
};

/// V_gt (and, through the flags, V_obs). Voxels are sorted by (ix, iy, iz).
class VoxelSet {
public:
    double resolution = 0.05;
    std::vector<GtVoxel> voxels;

    /// Rebuild the lookup after `voxels` changed. Sorts the voxels.
    void finalize();

    /// Index into `voxels`, -1 if the voxel is not in the set.
    int find(int ix, int iy, int iz) const;
    int findPoint(const Eigen::Vector3f& p) const;
    int findPoint(const Eigen::Vector3d& p) const;

    Eigen::Vector3d centre(const GtVoxel& v) const {
        return Eigen::Vector3d((v.ix + 0.5) * resolution, (v.iy + 0.5) * resolution,
                               (v.iz + 0.5) * resolution);
    }

    std::size_t size() const { return voxels.size(); }
    std::size_t numObservable() const;
    std::size_t numIgnore() const;
    std::size_t numConsistent() const;

private:
    std::unordered_map<uint64_t, int32_t> lookup_;  ///< never iterated
};

/// Majority label per voxel (ties: lowest sun37 id, ignore last) and the
/// consistency flag.
void buildGtVoxels(const std::vector<SurfaceSample>& samples, double resolution,
                   double consistency, VoxelSet& set);

bool writeVoxels(const std::string& path, const VoxelSet& set, std::string* error = nullptr);
bool readVoxels(const std::string& path, VoxelSet& set, std::string* error = nullptr);

// =============================================================================
// Real trajectory
// =============================================================================

struct RealPose {
    int frame_index = 0;
    Eigen::Matrix4d camera_to_world = Eigen::Matrix4d::Identity();  ///< axis-aligned frame
};

/// Read the text file written by scripts/benchmark/helix_sim_export_poses.py.
bool readRealPoses(const std::string& path, std::vector<RealPose>& poses, int* skipped_nonfinite,
                   std::string* error = nullptr);

// =============================================================================
// Navigable mask
// =============================================================================

struct NavReport {
    std::string mode;               ///< "seeded" or "fallback_largest"
    double footprint_area = 0.0;    ///< [m^2]
    double free_area = 0.0;         ///< footprint with clearance, all components
    double navigable_area = 0.0;    ///< the mask
    int num_free_components = 0;
    int num_navigable_components = 0;
    int largest_navigable_component_cells = 0;
    int num_real_poses = 0;
    int num_real_poses_in_grid = 0;
    int num_real_poses_in_free = 0;       ///< inside any clear footprint cell
    int num_real_poses_in_navigable = 0;
};

/// Footprint, flight-band occupancy, clearance, and the connected components
/// seeded by the real trajectory (the largest component when none is seeded).
void buildNavGrid(const std::vector<SurfaceSample>& samples, const Eigen::Vector3f& bbox_min,
                  const Eigen::Vector3f& bbox_max, const std::vector<Eigen::Vector2d>& real_xy,
                  const PrepareConfig& config, NavGrid& grid, NavReport& report);

// =============================================================================
// Observable set
// =============================================================================

struct ObservableReport {
    int num_viewpoints = 0;
    int num_frames = 0;
    long long num_in_range_hits = 0;
    long long num_backface_hits = 0;
    long long num_hits_outside_vgt = 0;  ///< in-range hits whose voxel is not in V_gt
    std::size_t num_observable = 0;
    std::size_t num_observable_front = 0;
};

/// Navigable cells on the viewpoint lattice (every viewpoint_spacing metres).
std::vector<Eigen::Vector2d> observableViewpoints(const NavGrid& grid, const PrepareConfig& config);

/// Set kVoxelObservable / kVoxelObservableFront on the V_gt voxels hit by
/// noise-free in-range rays from every viewpoint and heading.
void computeObservable(const Scene& scene, const Bvh& bvh, const NavGrid& grid,
                       const PrepareConfig& config, VoxelSet& set, ObservableReport& report);

// =============================================================================
// Start poses
// =============================================================================

struct StartPose {
    int id = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double yaw = 0.0;       ///< [rad]
    std::string how;        ///< trajectory_seeded, trajectory_fps, navmask_seeded, navmask_fps
    double clearance = 0.0; ///< [m] to the nearest flight-band obstacle
};

struct StartSet {
    std::string scan;
    uint64_t seed = 0;       ///< base seed
    uint64_t scan_seed = 0;  ///< scanSeed(seed, scan)
    double resolution = 0.05;
    double z_flight = 1.2;
    double clearance = 0.3;
    std::string navigable_mode;
    int num_trajectory_cells = 0;  ///< candidate cells offered by the real trajectory
    double min_separation = 0.0;   ///< [m] smallest pairwise distance of the starts
    std::vector<StartPose> starts;
};

/// Farthest-point sampling in the largest navigable component. Real-trajectory
/// cells are used while one is at least min_start_separation from the chosen
/// starts; the rest comes from the whole component. Seeded first pick and yaw.
void selectStarts(const NavGrid& grid, const std::vector<Eigen::Vector2d>& real_xy,
                  const PrepareConfig& config, const std::string& scan,
                  const std::string& navigable_mode, StartSet& set);

std::string startsToYaml(const StartSet& set);
bool writeStartsYaml(const std::string& path, const StartSet& set, std::string* error = nullptr);
bool readStartsYaml(const std::string& path, StartSet& set, std::string* error = nullptr);

// =============================================================================
// Instances
// =============================================================================

/// Tab-separated per-instance ground truth, one row per annotated object.
bool writeInstancesTsv(const std::string& path, const Scene& scene, std::string* error = nullptr);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_PREPARE_H
