/**
 * @file helix_loop_forecast.h
 * @brief What do these loop closures bring back? Asked thousands of times per decision.
 * @author Anonymous Authors
 * @date 2026
 *
 * A decision compares a few thousand motions, and every motion may close any
 * subset of its loops. HelixAccuracyModel::predict() answers one such question
 * with the covariance of every keyframe. The planner needs less, the surface
 * that is within the tolerance afterwards, and the questions have much in
 * common. So the same numbers are found in three steps.
 *
 * Per decision   With S the joint covariance of the keyframes, the rows
 *                    R_k S,   R_k = [ 1  0  -(c_y - y_k) ]
 *                                   [ 0  1    c_x - x_k  ]
 *                of the displacement of the surface centre c of every keyframe k.
 * Per motion     The error of loop l is z_l = J_i e_i + J_f (T_f e_n + noise),
 *                with the old keyframe i, the newest keyframe n and the motion
 *                T_f from there to the frame of the loop. So cov(e_k, z_l) =
 *                S(k, Q) B_l with the few keyframes Q that the loops of this
 *                motion are about, and cov(z_l, z_m) needs these alone.
 * Per set        The loops are closed one after another in this small space.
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
    void set(const HelixAccuracyModel& model, const std::vector<double>& weights,
             const std::vector<Eigen::Vector2d>& centres, const HelixToleranceTable& table, bool poses);

    /// What every keyframe is owed when its surface becomes usable with
    /// probability p, max(slope p - zero, 0), and the surface of the recent
    /// ones. One entry per keyframe, after set().
    void owe(const std::vector<double>& slope, const std::vector<double>& zero, const std::vector<double>& recent);

    /// Surface expected within the tolerance without any loop.
    double usable() const { return usable_; }

    /// The loops of one motion, see HelixAccuracyModel::predict().
    struct Motion {
        std::vector<int> about;       ///< Q: the newest keyframe, then the old ones
        Eigen::MatrixXd coefficients; ///< B, 3 columns for every loop
        Eigen::MatrixXd errors;       ///< covariance of all z_l
        std::vector<Eigen::Matrix3d> root;  ///< G with G G^T = information of the loop
        Eigen::MatrixXd head_loops;   ///< cov(last frame, z_l)
        Eigen::Matrix3d head = Eigen::Matrix3d::Zero();  ///< of the last frame, without a loop
        std::vector<double> times;    ///< at which every loop is closed
        Eigen::MatrixXd columns;      ///< S(:, Q), with poses only
    };
    /// `times[f]` is when frame f is taken.
    void begin(const std::vector<HelixPlanarPose>& frames, const std::vector<Eigen::Matrix3d>& odometry,
               const std::vector<HelixPredictedLoop>& loops, const std::vector<double>& times, Motion& motion) const;

    struct Outcome {
        double usable = 0.0;       ///< surface expected within the tolerance
        double owed = 0.0;         ///< see owe(), sum over all keyframes
        double recent = 0.0;       ///< surface of the recent keyframes expected within the tolerance
        /// When it comes back: the mean time of the loops, each one with what it adds to those before it.
        double when = 0.0;
        double trace = 0.0;        ///< of the covariances of all keyframes, with poses only
        double log_det = 0.0;      ///< mean over all keyframes, with poses only
        Eigen::Matrix3d head = Eigen::Matrix3d::Zero();  ///< covariance of the last frame
        std::vector<int> closed;   ///< the loops that pass the gate of the back end
    };
    /// Close the given loops of the motion, in ascending order. `when` is found on request.
    void close(const Motion& motion, const std::vector<int>& loops, bool when, Outcome& out) const;

private:
    const HelixAccuracyModel* model_ = nullptr;
    const HelixToleranceTable* table_ = nullptr;
    bool poses_ = false;
    double usable_ = 0.0;
    /// Only the keyframes with surface, one per row.
    Eigen::MatrixXd x_, y_;       ///< R S, for every column of S
    std::vector<int> with_;       ///< these keyframes
    Eigen::ArrayXd weight_;
    Eigen::ArrayXd slope_, zero_, recent_;
    double recent_now_ = 0.0;
    Eigen::ArrayXd xx_, xy_, yy_; ///< R S R^T
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_FORECAST_H
