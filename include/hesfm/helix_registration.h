/**
 * @file helix_registration.h
 * @brief Planar registration of depth frames through surfels, ROS-free, Eigen only.
 * @author Anonymous Authors
 * @date 2026
 *
 * A keyframe is reduced to surfels, one per voxel of its depth points with a
 * mean, a normal towards the sensor and the standard deviation of the mean
 * along the normal. Two frames are registered with point-to-plane ICP over
 * the three numbers a UAV cannot observe (x, y, yaw); heights are known.
 *
 * The result carries the information matrix of the measurement,
 *     H = sum_k J_k J_k^T / s_k^2,   J_k = (n_x, n_y, n . dq/dyaw),
 * so a corridor gives no information along its axis and an empty wall gives
 * none in two directions. H is deflated by `covariance_scale` (neighbouring
 * surfels are not independent) and limited by a floor on the covariance.
 */

#ifndef HESFM_HELIX_REGISTRATION_H
#define HESFM_HELIX_REGISTRATION_H

#include "hesfm/helix_pose_graph.h"

#include <Eigen/Core>

#include <cstdint>
#include <vector>

namespace hesfm {

struct HelixSurfel {
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    Eigen::Vector3f normal = Eigen::Vector3f::UnitX();  ///< unit, towards the sensor
    float sigma = 0.01F;  ///< [m] standard deviation of the position along the normal
    float turn = 0.0F;    ///< [rad] and of the heading of the normal
    int32_t view = 0;     ///< in a submap: which of its views it comes from
};

using HelixSurfelList = std::vector<HelixSurfel>;

struct HelixSurfelConfig {
    double voxel = 0.10;           ///< [m]
    int min_points = 4;            ///< returns inside the voxel
    int min_support = 12;          ///< returns inside its 3 x 3 x 3 block
    double max_range = 4.0;        ///< [m] farther returns are left out (noise grows with z^2)
    double max_planarity = 0.2;    ///< smallest eigenvalue / trace of the block
    double sigma_base = 0.002;     ///< [m] depth noise sigma_base + sigma_quadratic * range^2
    double sigma_quadratic = 0.005;
    double sigma_floor = 0.01;     ///< [m] added in quadrature (voxel discretisation)
};

/// Surfels of one frame. `points` and `sensor` are given in the frame the
/// surfels shall live in. Deterministic; sorted by voxel.
void helixExtractSurfels(const std::vector<Eigen::Vector3d>& points, const Eigen::Vector3d& sensor,
                         const HelixSurfelConfig& config, HelixSurfelList& out);

/// Surfels moved by a planar transform.
void helixTransformSurfels(const HelixSurfelList& in, const HelixPlanarPose& transform,
                           HelixSurfelList& out);

/// Nearest-surfel search on a dense cell grid.
class HelixSurfelIndex {
public:
    /// Copies the surfels, sorted by cell.
    void build(const HelixSurfelList& surfels, double cell);
    bool empty() const { return surfels_.empty(); }
    std::size_t size() const { return surfels_.size(); }
    const HelixSurfelList& surfels() const { return surfels_; }

    /// The nearest surfel within `radius` in xy and `max_dz` in z whose normal
    /// has a cosine of at least `min_cos` with `normal`; nullptr if none.
    const HelixSurfel* nearest(const Eigen::Vector3f& point, const Eigen::Vector3f& normal,
                               float radius, float max_dz, float min_cos) const;

private:
    double cell_ = 0.2;
    Eigen::Vector3f origin_ = Eigen::Vector3f::Zero();
    int nx_ = 0;
    int ny_ = 0;
    int nz_ = 0;
    std::vector<int32_t> start_;  ///< cell -> first surfel, size nx ny nz + 1
    HelixSurfelList surfels_;
};

/// The free space of one depth frame: how far it looked in every direction
/// before it met a surface. Built from its surfels; a direction without a
/// surfel says nothing.
class HelixFreeView {
public:
    void build(const HelixSurfelList& surfels, const Eigen::Vector3f& sensor);
    bool empty() const { return range_.empty(); }

    enum class Seen {
        Nothing,  ///< outside the view, or hidden behind a surface
        Surface,  ///< the view met a surface about there
        Through   ///< the view looked past this point: it was free
    };
    /// `point` in the frame of the surfels; `margin` [m] along the ray.
    Seen test(const Eigen::Vector3f& point, float margin) const;

private:
    Eigen::Vector3f sensor_ = Eigen::Vector3f::Zero();
    std::vector<float> range_;    ///< nearest surface around the direction [m], 0 = nothing known
    std::vector<float> farthest_; ///< of the cell itself
};

/// What both sides of a registration looked through.
struct HelixFreeSpace {
    const HelixFreeView* source = nullptr;   ///< in the source frame
    struct View {
        HelixPlanarPose pose;                ///< in the target frame
        const HelixFreeView* view = nullptr;
    };
    std::vector<View> target;
};

struct HelixRegistrationConfig {
    /// Correspondence radius [m]: starts at the prior uncertainty, within
    /// these limits, and shrinks by `radius_decay` per iteration.
    double max_radius = 1.0;
    double min_radius = 0.12;
    double radius_decay = 0.7;
    double max_dz = 0.12;              ///< [m] heights are known
    double min_cos = 0.8;              ///< between the normals of a pair
    int max_iterations = 30;
    double tolerance_xy = 5e-4;        ///< [m]
    double tolerance_yaw = 2e-4;       ///< [rad]
    int max_source = 700;              ///< source surfels used (every k-th above)
    double min_horizontal_normal = 0.35;  ///< floors and table tops say nothing about x, y, yaw

    // ---- acceptance ----
    int min_inliers = 60;
    /// Inliers over the source surfels that have any target surfel within
    /// `overlap_radius` [m] (the common part of the two views).
    double min_inlier_ratio = 0.6;
    double overlap_radius = 0.5;
    double max_rms = 0.05;             ///< [m] of the inlier residuals
    /// Two views of one place do not contradict each other. Share of the
    /// surfels of either side that would stand where the other side looked
    /// through, among those the other side could see. A repeated shape can fit
    /// better than the right place, but it puts surfaces into free space.
    double max_contradiction = 0.05;
    double free_margin = 0.3;          ///< [m] along the ray

    // ---- search, for predictions farther off than the iteration converges ----
    double search_from_xy = 0.15;      ///< [m] standard deviation of the prior
    double search_from_yaw = 0.05;     ///< [rad]
    double search_step_xy = 0.25;      ///< [m]
    double search_step_yaw = 0.06;     ///< [rad]
    double search_reach = 3.0;         ///< standard deviations
    int search_starts = 6;             ///< best poses of the grid that are refined
    /// Another solution with this share of the inliers makes the match ambiguous.
    double search_ambiguity = 0.8;

    // ---- the result as a measurement ----
    /// Undo the pull of the prior: the graph already knows it, and a result
    /// that leans on it where the geometry is weak would count it twice.
    bool independent = true;
    /// Normals are noisy, and a flat wall with noisy normals seems to hold the
    /// pose along the wall as well. The information that this noise makes up
    /// is taken off, times this factor (0: keep it).
    double normal_noise = 1.0;
    double covariance_scale = 10.0;
    double floor_xy = 0.01;            ///< [m] standard deviation
    double floor_yaw = 0.003;          ///< [rad] standard deviation
};

struct HelixRegistration {
    bool accepted = false;
    HelixPlanarPose pose;              ///< source frame in the target frame, best estimate with the prior
    HelixPlanarPose measurement;       ///< what the surfaces alone say, with this information:
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();  ///< of (x, y, yaw) in the target frame
    int inliers = 0;
    int common = 0;                    ///< source surfels in the common part
    double inlier_ratio = 0.0;
    double rms = 0.0;
    double contradiction = 0.0;        ///< share of surfels in the free space of the other side
    /// What the pairs with one view of the target say alone.
    struct View {
        int pairs = 0;
        HelixPlanarPose measurement;   ///< as above
        Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    };
    std::vector<View> views;
    int iterations = 0;
};

/// Information of a registration from its normal matrix: scaled, with the
/// covariance floor added. Works for a singular `hessian`.
Eigen::Matrix3d helixRegistrationInformation(const Eigen::Matrix3d& hessian,
                                             const HelixRegistrationConfig& config);

/// Register `source` (source frame) against `target` (target frame) starting
/// at `initial`, the predicted source pose in the target frame, whose
/// covariance `prior` also regularises the directions the geometry leaves
/// free. The prior is neither part of the returned information nor of the
/// returned measurement. When the prior is
/// wide, a grid over it gives the starts, the solution with the most inliers
/// is taken, and nothing is accepted when a different one is about as good.
/// With `free_space`, a solution that puts too many surfels where the other
/// side looked through is none.
HelixRegistration helixRegister(const HelixSurfelList& source, const HelixSurfelIndex& target,
                                const HelixPlanarPose& initial, const Eigen::Matrix3d& prior,
                                const HelixRegistrationConfig& config,
                                const HelixFreeSpace* free_space = nullptr);

}  // namespace hesfm

#endif  // HESFM_HELIX_REGISTRATION_H
