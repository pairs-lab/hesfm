/**
 * @file helix_pose_graph.h
 * @brief Planar pose graph (x, y, yaw) with joint covariances, ROS-free, Eigen only.
 * @author Anonymous Authors
 * @date 2026
 *
 * A visual-inertial UAV observes roll and pitch (gravity) and its height, so
 * its odometry drifts in x, y and yaw. The graph holds one pose per keyframe
 * and relative-pose factors between them (odometry, registration of depth
 * frames). The first pose is the origin of the map and never moves.
 *
 * Parametrisation. A pose is (x, y, yaw) in the map frame and its error is
 * additive in these three numbers. The error of a factor is taken in the
 * frame of its first pose:
 *     e_t   = R_i^T (t_j - t_i) - t_z
 *     e_yaw = wrap(yaw_j - yaw_i - yaw_z)
 *
 * With this choice the error of a map point p that pose i observed is
 *     dp = dt_i + dyaw_i * [-(p_y - y_i), p_x - x_i]^T,
 * linear in the pose error, which is what the planner needs to predict how
 * far a surface is from its true place.
 */

#ifndef HESFM_HELIX_POSE_GRAPH_H
#define HESFM_HELIX_POSE_GRAPH_H

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <cmath>
#include <memory>
#include <vector>

namespace hesfm {

/// Angle in (-pi, pi].
double helixWrapAngle(double angle);

/// A planar pose, or a planar rigid transform p -> R(yaw) p + (x, y).
struct HelixPlanarPose {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;

    HelixPlanarPose() = default;
    HelixPlanarPose(double px, double py, double pyaw) : x(px), y(py), yaw(pyaw) {}

    /// this * other: `other` given in the frame of this pose.
    HelixPlanarPose compose(const HelixPlanarPose& other) const;
    HelixPlanarPose inverse() const;
    /// inverse() * other: `other` seen from this pose.
    HelixPlanarPose between(const HelixPlanarPose& other) const;
    /// The point in the parent frame (z is kept).
    Eigen::Vector3d apply(const Eigen::Vector3d& point) const;
    double distanceTo(const HelixPlanarPose& other) const {
        return std::hypot(x - other.x, y - other.y);
    }
};

/// A relative-pose measurement: pose `to` seen from pose `from`.
struct HelixPoseFactor {
    int from = 0;
    int to = 0;
    HelixPlanarPose measurement;
    /// Information of (e_t, e_yaw), in the frame of `from`. May be singular
    /// (a registration in a corridor says nothing along the corridor).
    Eigen::Matrix3d information = Eigen::Matrix3d::Identity();
    /// Apply the robust kernel (loop closures). Odometry is never robust.
    bool robust = false;
};

struct HelixPoseGraphConfig {
    /// Cauchy kernel of the robust factors: weight 1 / (1 + chi2 / robust_chi2).
    double robust_chi2 = 11.34;
    int max_iterations = 15;
    /// Stop when the largest update of a pose is below this [m, rad].
    double tolerance = 1e-5;
};

/// Error of a factor for two poses, and its Jacobians when asked for.
Eigen::Vector3d helixFactorError(const HelixPlanarPose& from, const HelixPlanarPose& to,
                                 const HelixPlanarPose& measurement,
                                 Eigen::Matrix3d* jacobian_from = nullptr,
                                 Eigen::Matrix3d* jacobian_to = nullptr);

class HelixPoseGraph {
public:
    explicit HelixPoseGraph(const HelixPoseGraphConfig& config = HelixPoseGraphConfig());

    /// Append a pose; returns its index. The first one is fixed.
    int addPose(const HelixPlanarPose& initial);
    /// `from` and `to` must exist and differ.
    void addFactor(const HelixPoseFactor& factor);

    int size() const { return static_cast<int>(poses_.size()); }
    const HelixPlanarPose& pose(int index) const { return poses_[static_cast<std::size_t>(index)]; }
    const std::vector<HelixPlanarPose>& poses() const { return poses_; }
    const std::vector<HelixPoseFactor>& factors() const { return factors_; }

    /// Gauss-Newton with step halving. Returns the number of iterations, or
    /// -1 when the system could not be solved (the poses are then unchanged).
    int optimize();

    /// Weighted sum of squared errors (robust factors with their kernel).
    double cost() const;
    /// Squared Mahalanobis error of one factor at the current poses.
    double chi2(const HelixPoseFactor& factor) const;

    /// Joint covariance of all poses at the current estimate, 3n x 3n in the
    /// order (x, y, yaw) of pose 0, 1, ... The rows of pose 0 are zero.
    /// Returns false when the graph is not connected to the first pose.
    bool covariance(Eigen::MatrixXd& out) const;

    /// Covariance of the factor error between two poses (what a registration
    /// of `to` against `from` may find), in the frame of `from`.
    bool relativeCovariance(int from, int to, Eigen::Matrix3d& out) const;

    /// Covariance of one pose in the map frame.
    bool marginal(int index, Eigen::Matrix3d& out) const;

private:
    using Sparse = Eigen::SparseMatrix<double>;
    using Solver = Eigen::SimplicialLDLT<Sparse>;

    double robustWeight(const HelixPoseFactor& factor, double chi2) const;
    void linearize(const std::vector<HelixPlanarPose>& poses, Sparse& hessian,
                   Eigen::VectorXd* gradient) const;
    double costAt(const std::vector<HelixPlanarPose>& poses) const;
    /// Factorisation at the current poses, reused until something changes.
    const Solver* solver() const;
    /// Columns of the covariance for the three coordinates of `index`.
    bool columns(int index, Eigen::MatrixXd& out) const;

    /// Factorise in solver_. The elimination order only depends on which poses
    /// the factors link, so it is kept until a pose or a factor is added.
    bool factorize(const Sparse& hessian) const;

    HelixPoseGraphConfig config_;
    std::vector<HelixPlanarPose> poses_;
    std::vector<HelixPoseFactor> factors_;
    mutable std::unique_ptr<Solver> solver_;
    mutable bool ordered_ = false;     ///< solver_ knows the elimination order
    mutable bool factorized_ = false;  ///< and holds the factorisation at the current poses
    mutable bool solver_ok_ = false;
};

/// The information of a factor whose error also contains `covariance`:
/// (L^-1 + C)^-1 = L - L C (I + L C)^-1 L, valid for a singular L too.
Eigen::Matrix3d helixAddCovariance(const Eigen::Matrix3d& information, const Eigen::Matrix3d& covariance);

}  // namespace hesfm

#endif  // HESFM_HELIX_POSE_GRAPH_H
