/**
 * @file helix_usable_map.h
 * @brief Usable map: surface that is seen AND placed within a tolerance.
 * @author Anonymous Authors
 * @date 2026
 *
 * A surface that keyframe i observed is displaced by the error of that
 * keyframe. With the joint covariance S of all keyframes, the displacement at
 * the centre c_i of what keyframe i saw is Gaussian with covariance
 *     J_i S_ii J_i^T,   J_i = [1 0 -(c_y - y_i); 0 1 (c_x - x_i)],
 * and the surface is usable with probability P_i = Pr(|displacement| <= eps).
 * A surface that several keyframes saw is only as good as the least certain of
 * them, so this one holds it. With w_i the surface that keyframe i holds, the
 * expected usable map is U = sum_i w_i P_i.
 *
 * The frames of a motion may recognise old places. This moves the whole
 * trajectory closer to the truth and brings back sum_i w_i (P_i' - P_i).
 * helix_usable_planner.h weighs this against the time that the motion takes.
 *
 * HelixSurfaceGrid    what the keyframes saw, and what a view would show again
 * HelixAccuracyModel  joint covariance and its prediction along a motion
 *
 * helix_loop_forecast.h gives the numbers of the second one faster.
 */

#ifndef HESFM_HELIX_USABLE_MAP_H
#define HESFM_HELIX_USABLE_MAP_H

#include "hesfm/helix_pose_graph.h"
#include "hesfm/helix_registration.h"

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace hesfm {

// =============================================================================
// Tolerance
// =============================================================================

/// Pr(|e| <= tolerance) of a planar Gaussian error e with this covariance.
double helixWithinTolerance(const Eigen::Matrix2d& covariance, double tolerance);

/// The same from a table over the two standard deviations (bilinear in their
/// logarithms, error below 0.003). For the inner loop of the planner.
class HelixToleranceTable {
public:
    explicit HelixToleranceTable(double tolerance);
    double tolerance() const { return tolerance_; }
    double operator()(const Eigen::Matrix2d& covariance) const;
    /// The same for n covariances [xx xy; xy yy], several at a time.
    void within(const double* xx, const double* xy, const double* yy, double* out, int n) const;

private:
    static constexpr int kSteps = 96;
    double lookup(double xx, double xy, double yy) const;
    double tolerance_;
    double scale_ = 0.0;         ///< 1 / variance at the first step
    std::vector<double> value_;  ///< kSteps x kSteps
};

/// log det of a pose covariance, limited to a millimetre and a tenth of a
/// milliradian (the first pose has no covariance).
double helixLogDeterminant(const Eigen::Matrix3d& covariance);

// =============================================================================
// Surfaces
// =============================================================================

struct HelixSurfaceGridConfig {
    double unit = 0.1;            ///< [m] edge of one unit of surface
    double cell = 0.2;            ///< [m] edge of a cell of the view grid
    double range = 4.0;           ///< [m] of the camera (surfels end here)
    double fov_h = 1.5184364492350666;   ///< [rad] 87 degrees
    double fov_v = 1.0122909661567112;   ///< [rad] 58 degrees
    double pitch_down = 0.3490658503988659;  ///< [rad] 20 degrees
    int rays_h = 24;
    int rays_v = 10;
    double min_horizontal_normal = 0.35;  ///< only these surfaces register a view
    /// [m] An old keyframe shows a surface again when it saw one with the same
    /// side in this cell or in one next to it, and in the same metre of height:
    /// the measure by which the back end picks the old places it tries.
    double place = 0.4;
};

/// What a camera would show of the known vertical surfaces.
struct HelixPredictedView {
    struct Overlap {
        int keyframe = 0;
        double share = 0.0;  ///< of the view's surface that the keyframe has seen
    };
    HelixPlanarPose pose;
    std::vector<int32_t> ends;      ///< cells the rays end on, one entry per ray
    int unknown = 0;                ///< rays that reach unknown space first
    double total = 0.0;             ///< all rays that show a vertical surface, those into unknown space a new one
    std::vector<Overlap> overlaps;  ///< largest share first
    std::vector<int> count, touched, places, places_touched;  ///< scratch
};

class HelixSurfaceGrid {
public:
    explicit HelixSurfaceGrid(const HelixSurfaceGridConfig& config = HelixSurfaceGridConfig());

    /// Keyframe `size()` saw these surfels (planar body frame) from `pose` at
    /// the height `z`. Returns the number of new units of surface.
    int addKeyframe(const HelixPlanarPose& pose, double z, double path_length, const HelixSurfelList& surfels);

    int size() const { return static_cast<int>(keyframes_.size()); }
    /// Units of surface seen so far.
    std::size_t units() const { return units_.size(); }
    /// The surface of keyframe `index` when every view counts alike: sum over
    /// its units of 1 / (number of keyframes that saw the unit).
    double weight(int index) const { return keyframes_[static_cast<std::size_t>(index)].weight; }
    /// Centre of that surface, map frame.
    Eigen::Vector2d centre(int index) const;
    /// Surface as the map score counts it. A unit is only as good as the least
    /// certain keyframe that has seen it, so that one holds it. `sure[k]` is the
    /// probability that what keyframe k shows is within the tolerance.
    struct Holding {
        std::vector<double> weight;      ///< of every keyframe: units it holds
        std::vector<double> found;       ///< units it was the first to see
        std::vector<double> found_sure;  ///< sum of sure[] of their holders
    };
    void hold(const std::vector<double>& sure, Holding& out) const;
    /// Normal matrix of a rigid displacement (x, y, yaw about the origin) that
    /// is fitted to that surface: sum of T_p^T T_p, T_p = [1 0 -p_y; 0 1 p_x].
    Eigen::Matrix3d placement(int index) const;
    double pathLength(int index) const { return keyframes_[static_cast<std::size_t>(index)].path; }
    const HelixPlanarPose& pose(int index) const {
        return keyframes_[static_cast<std::size_t>(index)].pose;
    }
    /// Mean number of vertical surfels of a keyframe.
    double meanVerticalSurfels() const;

    /// Lets the rays of predictView() jump over free space until the next
    /// addKeyframe(). Speed only.
    void prepareViews();
    /// The view of a camera at `pose` (height `z`) and the keyframes with a
    /// path length of at most `max_path` that have seen at least the share
    /// `min_overlap` of the vertical surface in it, the new one included.
    void predictView(const HelixPlanarPose& pose, double z, double max_path, double min_overlap,
                     HelixPredictedView& out) const;

    /// Normal matrix of a registration of the view (pose `to`) in the frame of
    /// a keyframe (pose `from`), for one surfel per ray that ends on a surface
    /// that one of the keyframes first .. last (its submap) has seen.
    Eigen::Matrix3d normalMatrix(const HelixPredictedView& view, int keyframe, int first, int last) const;

    const HelixSurfaceGridConfig& config() const { return config_; }

private:
    struct Keyframe {
        HelixPlanarPose pose;
        double path = 0.0;
        double weight = 0.0;
        Eigen::Vector2d moment = Eigen::Vector2d::Zero();
        double square = 0.0;  ///< second moment about the origin
        int vertical = 0;
    };
    struct Cell {
        Eigen::Vector3f normal = Eigen::Vector3f::Zero();    ///< sum
        Eigen::Vector3f position = Eigen::Vector3f::Zero();  ///< sum
        float precision = 0.0F;                              ///< sum of 1 / sigma^2
        int count = 0;
        int32_t place = -1;     ///< index into places_
        std::vector<int> seen;  ///< keyframes, ascending
    };

    /// Index of a grid cell, growing the grid when `grow`; -1 outside.
    long locate(int x, int y, int z) const;
    void grow(const Eigen::Vector3i& low, const Eigen::Vector3i& high);
    /// The keyframes that show this place, an empty list when it is new.
    int32_t placeAt(int x, int y, int band, int side);
    /// What the rays of a frame passed on their way to `surfels` (body frame),
    /// or to the end of the range where there is none, is known from now on.
    void see(const HelixPlanarPose& pose, double z, const HelixSurfelList& surfels);

    HelixSurfaceGridConfig config_;
    std::vector<Eigen::Vector3f> rays_;  ///< body frame, yaw 0
    std::vector<Keyframe> keyframes_;
    std::unordered_map<uint64_t, std::vector<int>> units_;
    std::vector<Cell> cells_;
    /// Dense grid: for every cell and side (normal quadrant) an index into
    /// cells_, or -1.
    Eigen::Vector3i low_ = Eigen::Vector3i::Zero();
    Eigen::Vector3i dims_ = Eigen::Vector3i::Zero();
    std::vector<std::array<int32_t, 4>> grid_;
    std::vector<uint8_t> known_;  ///< the same cells: 1 a ray has passed here, 2 and met a floor or a table
    /// The same cells: all others up to this many cells away along every axis
    /// were passed by a ray and hold no surface. Empty: not known.
    std::vector<uint8_t> clear_;
    std::unordered_map<uint64_t, int32_t> place_index_;
    std::vector<std::vector<int>> places_;  ///< keyframes, ascending
};

// =============================================================================
// Accuracy along a motion
// =============================================================================

/// A loop closure that a frame of a motion would give.
struct HelixPredictedLoop {
    int frame = 0;      ///< index into the frames of the motion
    int keyframe = 0;   ///< the old keyframe (`from` of the factor)
    double overlap = 1.0;  ///< share of the view that it has seen
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();  ///< frame of the keyframe
};

/// Probability that a frame closes a loop with an old place that has seen this
/// share of its view. The back end tries a place only when the real overlap is
/// large enough, and matches it better when there is more of it. A logistic
/// curve, fitted to recorded flights in which every frame that sees an old
/// place is another try, on its own.
double helixLoopChance(double overlap);

class HelixAccuracyModel {
public:
    /// Take the joint covariance of a graph, and its poses or the poses of
    /// the same keyframes in the frame of the planner's map. False when the
    /// graph has no covariance (the model is then empty).
    bool update(const HelixPoseGraph& graph, const std::vector<HelixPlanarPose>* poses = nullptr);
    /// Set both directly (tests).
    void set(const std::vector<HelixPlanarPose>& poses, const Eigen::MatrixXd& covariance);

    /// Count all errors from the best place of the whole map instead of from
    /// the first pose: the rigid displacement that is fitted to the surface is
    /// taken off, `placement[k]` for the one of keyframe k
    /// (HelixSurfaceGrid::placement()). What a loop closure measures is the
    /// same before and after a rigid displacement, so relative covariances and
    /// predict() stay exact.
    void place(const std::vector<Eigen::Matrix3d>& placement);
    /// The marginal covariances that place() would leave, one per keyframe. The
    /// last place counts alone, whatever the model was placed by before.
    std::vector<Eigen::Matrix3d> placed(const std::vector<Eigen::Matrix3d>& placement) const;

    int size() const { return static_cast<int>(poses_.size()); }
    bool empty() const { return poses_.empty(); }
    const HelixPlanarPose& pose(int index) const { return poses_[static_cast<std::size_t>(index)]; }
    Eigen::Matrix3d marginal(int index) const {
        return covariance_.block<3, 3>(3 * index, 3 * index);
    }
    /// Joint covariance of all keyframes, 3 rows and columns each.
    const Eigen::MatrixXd& covariance() const { return covariance_; }

    /// Covariance of the displacement of `point` relative to keyframe `from`,
    /// for a point that keyframe `to` saw, in the frame of `from`.
    Eigen::Matrix2d relativePointCovariance(int from, int to, const Eigen::Vector2d& point) const;
    /// Covariance of keyframe `to` relative to keyframe `from`, in its frame.
    Eigen::Matrix3d relativeCovariance(int from, int to) const;

    struct Prediction {
        std::vector<Eigen::Matrix3d> marginals;  ///< of the keyframes, after the motion
        Eigen::Matrix3d head = Eigen::Matrix3d::Zero();  ///< of the last frame
        std::vector<Eigen::Matrix3d> frames;     ///< of every frame when it was taken
        int loops = 0;                           ///< that passed the gate
        /// Every loop, one after another, takes b m b^T off the joint covariance of the keyframes.
        struct Change {
            int loop = 0;  ///< its place in the list
            Eigen::Matrix<double, Eigen::Dynamic, 3> b;
            Eigen::Matrix3d m;
        };
        std::vector<Change> changes;
    };

    /// The back end tries a loop only while the relative pose is known this
    /// well (standard deviations). Predicted loops outside are left out.
    void setGate(double max_xy, double max_yaw) {
        gate_xy_ = max_xy;
        gate_yaw_ = max_yaw;
    }
    /// Is a relative pose with this covariance inside?
    bool passes(const Eigen::Matrix3d& covariance) const {
        return covariance(0, 0) <= gate_xy_ * gate_xy_ && covariance(1, 1) <= gate_xy_ * gate_xy_ &&
               covariance(2, 2) <= gate_yaw_ * gate_yaw_;
    }

    /// Covariances after a motion that starts at the newest keyframe, passes
    /// `frames` and closes `loops` (sorted by frame). `odometry[k]` is the
    /// covariance of the step to frame k in the frame of the pose before it.
    void predict(const std::vector<HelixPlanarPose>& frames,
                 const std::vector<Eigen::Matrix3d>& odometry,
                 const std::vector<HelixPredictedLoop>& loops, Prediction& out) const;

private:
    /// Displacement of the whole map that fits pose errors best, as a function of these (3 x 3n), false: none.
    bool fitOf(const std::vector<Eigen::Matrix3d>& placement, Eigen::Matrix<double, 3, Eigen::Dynamic>& fit) const;

    std::vector<HelixPlanarPose> poses_;
    Eigen::MatrixXd covariance_;
    double gate_xy_ = 1e9;
    double gate_yaw_ = 1e9;
};

/// Covariance of the displacement of a point seen from `pose`.
Eigen::Matrix2d helixPointCovariance(const HelixPlanarPose& pose, const Eigen::Matrix3d& covariance,
                                     const Eigen::Vector2d& point);

}  // namespace hesfm

#endif  // HESFM_HELIX_USABLE_MAP_H
