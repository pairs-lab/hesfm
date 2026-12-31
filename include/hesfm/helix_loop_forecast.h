/**
 * @file helix_loop_forecast.h
 * @brief What do these loop closures bring back? Asked for hundreds of motions per decision.
 * @author Anonymous Authors
 * @date 2026
 *
 * A decision compares hundreds of motions, each with loops of its own.
 * HelixAccuracyModel::predict() answers one such question with the covariance
 * of every keyframe. The planner needs less, the surface that is within the
 * tolerance afterwards, and the questions have much in common. So the same
 * numbers are found in two steps.
 *
 * Per decision   With S the joint covariance of the keyframes, the rows
 *                    R_k S,   R_k = [ 1  0  -(c_y - y_k) ]
 *                                   [ 0  1    c_x - x_k  ]
 *                of the displacement of the surface centre c of every keyframe k.
 * Per motion     The error of loop l is z_l = J_i e_i + J_f (T_f e_n + noise),
 *                with the old keyframe i, the newest keyframe n and the motion
 *                T_f from there to the frame of the loop. So cov(e_k, z_l) =
 *                S(k, Q) B_l with the few keyframes Q that the loops of this
 *                motion are about, and cov(z_l, z_m) needs these alone. The
 *                loops are closed one after another in this small space.
 *                Together they take D_k D_k^T off the covariance of the surface
 *                of keyframe k, D_k = R_k S(k, Q) V with one V for all of them.
 */

#ifndef HESFM_HELIX_LOOP_FORECAST_H
#define HESFM_HELIX_LOOP_FORECAST_H

#include "hesfm/helix_usable_map.h"

#include <Eigen/Core>

#include <vector>

namespace hesfm {

class HelixLoopForecast {
public:
    /// Take what is known at this decision. `weights[k]` is the surface of
    /// keyframe k and `centres[k]` where it lies. The model and the table must
    /// stay as they are while the forecast is in use. With `poses` it also
    /// gives the trace and the determinant of the covariances of all keyframes.
    /// With `landmark_noise` [m] it gives the log determinants of the surface,
    /// every covariance with this much noise of the camera on top.
    void set(const HelixAccuracyModel& model, const std::vector<double>& weights,
             const std::vector<Eigen::Vector2d>& centres, const HelixToleranceTable& table, bool poses,
             double landmark_noise = 0.0);

    /// Surface expected within the tolerance without any loop.
    double usable() const { return usable_; }
    /// Outcome::landmarks without any loop.
    double landmarks() const { return landmarks_; }

    struct Outcome {
        double usable = 0.0;       ///< surface expected within the tolerance
        double trace = 0.0;        ///< of the covariances of all keyframes, with poses only
        double log_det = 0.0;      ///< mean over all keyframes, with poses only
        double landmarks = 0.0;    ///< log determinants of the surface, summed with its weights, with landmark noise only
        std::vector<int> closed;   ///< the loops that pass the gate of the back end
    };
    /// Close the loops of a motion in their order, see HelixAccuracyModel::predict().
    Outcome close(const std::vector<HelixPlanarPose>& frames, const std::vector<Eigen::Matrix3d>& odometry,
                  const std::vector<HelixPredictedLoop>& loops) const;

private:
    /// The errors of the loops of one motion.
    struct Errors {
        std::vector<int> about;       ///< Q: the newest keyframe, then the old ones
        Eigen::MatrixXd coefficients; ///< B, 3 columns for every loop
        Eigen::MatrixXd covariance;   ///< of all z_l
    };
    Errors errorsOf(const std::vector<HelixPlanarPose>& frames, const std::vector<Eigen::Matrix3d>& odometry,
                    const std::vector<HelixPredictedLoop>& loops) const;
    /// Weighted sum of the log determinants of these covariances with the noise of the camera, 0 without it.
    double landmarksOf(const double* weight, const double* xx, const double* xy, const double* yy, int count) const;

    const HelixAccuracyModel* model_ = nullptr;
    const HelixToleranceTable* table_ = nullptr;
    bool poses_ = false;
    double landmark_variance_ = 0.0;
    double usable_ = 0.0;
    double landmarks_ = 0.0;
    /// Only the keyframes with surface, one per row.
    Eigen::MatrixXd x_, y_;       ///< R S, for every column of S
    Eigen::ArrayXd weight_;
    Eigen::ArrayXd xx_, xy_, yy_; ///< R S R^T
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_FORECAST_H
