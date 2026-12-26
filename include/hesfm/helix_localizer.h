/**
 * @file helix_localizer.h
 * @brief Pose-graph back end of HELIX: odometry, submap registration, loop closures.
 * @author Anonymous Authors
 * @date 2026
 *
 * One keyframe per depth frame. Every keyframe adds
 *   - an odometry factor to the previous keyframe,
 *   - a sequential factor: registration against the submap of the last metres,
 *   - loop factors: registration against older submaps that show the same
 *     surfaces from a compatible side.
 * A registration is used only when enough surfels agree and when its
 * correction is plausible under the joint covariance of the graph. No ground
 * truth is used anywhere.
 */

#ifndef HESFM_HELIX_LOCALIZER_H
#define HESFM_HELIX_LOCALIZER_H

#include "hesfm/helix_pose_graph.h"
#include "hesfm/helix_registration.h"

#include <Eigen/Core>

#include <cstdint>
#include <vector>

namespace hesfm {

struct HelixLocalizerConfig {
    HelixPoseGraphConfig graph;
    HelixRegistrationConfig registration;

    // ---- odometry ----
    /// Floors added to every odometry covariance (standard deviations), so
    /// that a pure rotation does not become a rigid link.
    double odometry_floor_xy = 0.003;    ///< [m]
    double odometry_floor_yaw = 0.0005;  ///< [rad]

    // ---- submaps ----
    /// The submap of keyframe j joins the keyframes within this many metres
    /// of travel and this many keyframes of j.
    double submap_path = 2.5;            ///< [m]
    int submap_keyframes = 4;
    double index_cell = 0.15;            ///< [m] cell of the nearest-surfel grid
    /// A loop with a submap inherits the errors of the poses inside it.
    bool submap_error = true;
    /// Every surfel of a submap ties the keyframe to the view it comes from,
    /// one factor per view (false: one factor to the centre of the submap).
    bool per_view = true;

    // ---- factors ----
    bool sequential = true;
    bool loops = true;
    double loop_min_path = 5.0;          ///< [m] travel between the two keyframes of a loop
    int max_loops_per_keyframe = 2;
    double min_overlap = 0.3;            ///< share of the keyframe's surfels an older one shows
    double gate_chi2 = 16.27;            ///< 3 degrees of freedom, 99.9 %
    /// A loop is only tried while the relative pose is known this well (the
    /// registration converges from about this far).
    double max_prior_xy = 1.0;           ///< [m] standard deviation
    double max_prior_yaw = 0.35;         ///< [rad] standard deviation

    // ---- overlap signature ----
    double signature_cell = 0.4;         ///< [m]
    int signature_samples = 150;
};

struct HelixLocalizerStats {
    int keyframes = 0;
    int sequential_tried = 0;
    int sequential_added = 0;
    int loops_tried = 0;
    int loops_added = 0;
    int rejected_registration = 0;  ///< loop registrations that did not pass
    int rejected_gate = 0;          ///< loop registrations outside the covariance gate
    int optimizations = 0;
};

struct HelixLoopRecord {
    int from = 0;                   ///< older keyframe
    int to = 0;                     ///< newer keyframe
    double overlap = 0.0;
    double prior_xy = 0.0;          ///< [m] standard deviation of the prediction
    std::size_t first_factor = 0;   ///< in the graph
    std::size_t factors = 0;
    HelixRegistration registration;
};

class HelixLocalizer {
public:
    explicit HelixLocalizer(const HelixLocalizerConfig& config = HelixLocalizerConfig());

    /// Add a keyframe. `odometry` is its pose in the frame of the previous
    /// keyframe and `odometry_covariance` the covariance of that increment
    /// (both ignored for the first keyframe, which is the map origin at
    /// `origin`). `path_length` is the distance travelled so far. The surfels
    /// live in the planar body frame of the keyframe (origin at the body, x
    /// forward, z the height above the map plane; the camera is at the body,
    /// `sensor_height` above that plane). Returns the index.
    int addKeyframe(const HelixPlanarPose& odometry, const Eigen::Matrix3d& odometry_covariance,
                    double path_length, const HelixSurfelList& surfels,
                    const HelixPlanarPose& origin = HelixPlanarPose(), double sensor_height = 1.2);

    const HelixLocalizerConfig& config() const { return config_; }
    const HelixPoseGraph& graph() const { return graph_; }
    const HelixPlanarPose& pose(int index) const { return graph_.pose(index); }
    int size() const { return graph_.size(); }
    double pathLength(int index) const { return keyframes_[static_cast<std::size_t>(index)].path; }
    const HelixLocalizerStats& stats() const { return stats_; }
    const std::vector<HelixLoopRecord>& loops() const { return loops_; }

    /// Share of the surfels of keyframe `query` that keyframe `reference`
    /// shows too, under the current estimate (same place within about one
    /// signature cell, same side of the surface).
    double overlap(int query, int reference) const;

private:
    struct Keyframe {
        double path = 0.0;
        HelixSurfelList surfels;
        HelixFreeView free;
        std::vector<uint32_t> signature;       ///< sorted cell keys, dilated by one cell
        std::vector<std::size_t> samples;      ///< indices into `surfels`
    };

    void buildSignature(Keyframe& keyframe) const;
    /// Surfels and views of the keyframes around `center` (indices in
    /// [low, high]) in the frame of `center`.
    void buildSubmap(int center, int low, int high, HelixSurfelIndex& index, HelixFreeSpace& space,
                     std::vector<int>& members) const;
    bool tryFactor(int from, int to, int low, int high, bool loop, double overlap);

    HelixLocalizerConfig config_;
    HelixPoseGraph graph_;
    std::vector<Keyframe> keyframes_;
    std::vector<HelixLoopRecord> loops_;
    HelixLocalizerStats stats_;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOCALIZER_H
