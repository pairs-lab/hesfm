/**
 * @file localization.h
 * @brief Localisation of a simulated episode: odometry with drift, the pose
 *        graph back end, and the usable coverage of the map it gives.
 * @author Anonymous Authors
 * @date 2026
 *
 * Every frame is a keyframe. The odometry is the true motion plus the noise
 * of OdometryDrift; the back end (hesfm::HelixLocalizer) registers the noisy
 * depth of the frame to earlier ones. The dense map and the free-space layer
 * of the simulator keep the true pose, as everywhere in the protocol; a
 * planner may read the uncertainty of the back end, never the true error.
 *
 * Usable coverage. A ground-truth surface voxel of V_obs counts at time t
 * when a noise-free in-range ray has hit it by t AND the map puts it within
 * `eps` of its true place: the root mean square, over the keyframes that saw
 * it, of the planar displacement caused by the pose error of the keyframe.
 * With perfect poses this is the sensor coverage C_s.
 *
 * The frame of a map is arbitrary, so the map as a whole is first laid over
 * the building ("placed"), as maps and trajectories are before they are
 * scored. The same in the frame of the first pose ("usable") is kept as well.
 */

#ifndef HESFM_HELIX_SIM_LOCALIZATION_H
#define HESFM_HELIX_SIM_LOCALIZATION_H

#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/layers.h"
#include "helix_sim/prepare.h"

#include "hesfm/helix_localizer.h"

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <vector>

namespace helix_sim {

/// What a frame saw: its true pose and the V_obs voxels it hit (sorted).
struct SeenFrame {
    hesfm::HelixPlanarPose pose;
    std::vector<int32_t> hits;
};

/// The V_obs voxels with a noise-free in-range hit, sorted, without repeats.
std::vector<int32_t> observedVoxels(const RenderedFrame& frame, const VoxelSet& voxels);

/// The surfels of the noisy depth returns in the planar body frame of
/// `pose` (z = height in the map).
void frameSurfels(const RenderedFrame& frame, const hesfm::HelixPlanarPose& pose, double z,
                  const hesfm::HelixSurfelConfig& config, hesfm::HelixSurfelList& out);

/// Usable share of V_obs for a set of keyframes and their pose estimates.
class UsableCoverage {
public:
    explicit UsableCoverage(const VoxelSet& voxels);
    std::size_t observable() const { return observable_; }

    /// One share per tolerance in `eps` [m]. `estimates` may be longer than
    /// the first `count` frames that are used.
    std::vector<double> shares(const std::vector<SeenFrame>& frames, std::size_t count,
                               const std::vector<hesfm::HelixPlanarPose>& estimates,
                               const std::vector<double>& eps);
    /// The rigid motion that lays the whole map of the last shares() over the
    /// building so that most of it is usable. The search is a least squares fit
    /// over all voxels, then up to ten times over those that it leaves within
    /// 1.5 `eps`, as in trimmed ICP. A map that has broken into parts has a best
    /// place for each of them, so it also starts where every tenth keyframe is
    /// in its true place, with a part of the voxels. The best place of these is
    /// refined with all voxels and taken when more of them are usable there.
    hesfm::HelixPlanarPose placement(double eps) const;
    /// The usable share of that map after a rigid motion.
    double placedShare(const hesfm::HelixPlanarPose& motion, double eps) const;
    /// Root mean square displacement of every V_gt voxel in the last shares()
    /// after a rigid motion [m], negative when no keyframe saw it.
    std::vector<float> displacements(const hesfm::HelixPlanarPose& motion = hesfm::HelixPlanarPose()) const;

private:
    /// Voxels that a keyframe saw, in columns, so that a loop over them is fast.
    struct Seen {
        std::vector<uint32_t> voxel;
        std::vector<double> px, py;    ///< the true place
        std::vector<double> qx, qy;    ///< the mean of its places on the map
        std::vector<double> variance;  ///< mean square distance of these places from their mean
        void clear();
        void add(const Seen& other, std::size_t i);
    };
    /// Trimmed least squares from `motion` (null: from the fit over all voxels) over these voxels.
    static hesfm::HelixPlanarPose fit(const Seen& voxels, const hesfm::HelixPlanarPose* motion, double eps);
    /// How many of these voxels are usable after a rigid motion.
    static std::size_t good(const Seen& voxels, const hesfm::HelixPlanarPose& motion, double eps);

    std::vector<Eigen::Vector2f> centre_;  ///< of every V_gt voxel
    std::size_t observable_ = 0;
    std::vector<Eigen::Vector2d> sum_;     ///< of the displacements
    std::vector<double> sum_sq_;
    std::vector<uint16_t> seen_;
    Seen all_;   ///< every voxel that a keyframe saw
    Seen part_;  ///< some of them for the search
    std::vector<hesfm::HelixPlanarPose> back_;  ///< of every tenth keyframe: the motion that takes its error off
};

/// The scores of 3D reconstruction, by nearest neighbour, of the map that a
/// set of keyframes and their pose estimates give. An independent check of
/// UsableCoverage: a wall that slides along itself is not an error here.
class MapScores {
public:
    explicit MapScores(const VoxelSet& voxels);

    struct Score {
        double completion = 0.0;  ///< share of V_obs with a map point within the distance
        double precision = 0.0;   ///< share of the map points within it of a true surface
        double f() const {
            return completion + precision > 0.0 ? 2.0 * completion * precision / (completion + precision) : 0.0;
        }
    };
    /// The map as the robot has it: the hit voxels, moved by the pose error of
    /// the keyframe that saw them, one per cell of 2.5 cm. Fourth entry: how
    /// far the point was moved [m].
    std::vector<Eigen::Vector4f> points(const std::vector<SeenFrame>& frames, std::size_t count,
                                        const std::vector<hesfm::HelixPlanarPose>& estimates) const;
    /// One score per distance [m].
    std::vector<Score> scores(const std::vector<SeenFrame>& frames, std::size_t count,
                              const std::vector<hesfm::HelixPlanarPose>& estimates,
                              const std::vector<double>& distances) const;

private:
    std::vector<Eigen::Vector3f> centre_;  ///< of every V_gt voxel
    std::vector<uint8_t> observable_;
    std::size_t num_observable_ = 0;
};

/// The seed of odometry noise draw `draw`. The same in a run and in a replay.
uint64_t odometryDrawSeed(uint64_t draw);

/// The rigid motion in the plane that lays the estimated trajectory over the
/// true one, and the root mean square of the position errors that remain, the
/// absolute trajectory error [m]. The first frames, one per estimate.
struct TrajectoryFit {
    hesfm::HelixPlanarPose motion;
    double error = 0.0;
};
TrajectoryFit fitTrajectory(const std::vector<SeenFrame>& frames, const std::vector<hesfm::HelixPlanarPose>& estimates);

/// Loop closures that are off by more than 0.15 m or 3 degrees and by more
/// than their covariance explains (99.9 %).
int countFalseLoops(const hesfm::HelixLocalizer& localizer, const std::vector<SeenFrame>& frames);

struct LocalizationConfig {
    DriftConfig drift;                   ///< of the odometry
    double believed = 1.0;               ///< variance the robot believes / real one
    uint64_t draw = 0;                   ///< which noise
    std::vector<double> eps = {0.05, 0.1, 0.2, 0.3, 0.5};  ///< [m]
    double time_step = 5.0;              ///< [s] between two values of the usable coverage
    int replays = 0;                     ///< so many noise draws on the finished flight
    uint64_t first_draw = 0;             ///< the first of them
    hesfm::HelixLocalizerConfig backend;
    hesfm::HelixSurfelConfig surfels;
};

/// Apply "key=value;key=value": q_xy, q_psi, q_turn, bias_scale, bias_psi, believed, draw,
/// sequential, loops, covariance_scale, max_contradiction, time_step, replays, first_draw.
bool parseLocalization(const std::string& text, LocalizationConfig& config, std::string& error);

class LocalizationLayer : public FrameObserver {
public:
    /// `voxels` must outlive the layer.
    LocalizationLayer(const LocalizationConfig& config, const VoxelSet& voxels);

    void onFrame(const FrameObservation& observation) override;
    /// After the last frame: the value of the usable coverage at the end, and
    /// the finished flight under the other noise draws (config.replays).
    void finish();

    struct Keyframe {
        hesfm::HelixPlanarPose pose;     ///< true
        double z = 0.0;
        double path = 0.0;               ///< [m] travelled so far
        hesfm::HelixSurfelList surfels;  ///< planar body frame
    };
    const std::vector<Keyframe>& keyframes() const { return keyframes_; }
    const hesfm::HelixLocalizer& backend() const { return backend_; }
    const LocalizationConfig& config() const { return config_; }

    /// Usable coverage AUC over 0 .. `time_range` per tolerance.
    std::vector<double> usableAuc(double time_range) const { return auc(usable_, time_range); }
    std::vector<double> placedAuc(double time_range) const { return auc(placed_, time_range); }

    std::string cycleJson() const;
    std::string resultJson(double time_range) const;
    double ms() const { return ms_; }
    double time() const { return time_; }  ///< [s] of the last frame

private:
    /// The flight of this layer under another noise draw.
    struct Replay {
        uint64_t draw = 0;
        std::vector<double> times;
        std::vector<std::vector<double>> usable;
        std::vector<std::vector<double>> placed;
        double final_error = 0.0;
        double rmse_final = 0.0;
        double trajectory_error = 0.0;  ///< [m] of fitTrajectory() at the end
        MapScores::Score map;           ///< of the map at the end after this fit, at the smallest tolerance
        int loops_added = 0;
        int false_loops = 0;
    };

    void add(Keyframe keyframe, SeenFrame seen, double time);
    void sample();
    void replay(uint64_t draw);
    double rmseFinal() const;
    std::vector<double> auc(const std::vector<std::vector<double>>& curves, double time_range) const;

    LocalizationConfig config_;
    const VoxelSet& voxels_;
    OdometryDrift drift_;
    hesfm::HelixLocalizer backend_;
    UsableCoverage coverage_;
    std::vector<SeenFrame> frames_;
    std::vector<Keyframe> keyframes_;
    hesfm::HelixPlanarPose previous_;    ///< last odometry pose

    std::vector<double> frame_times_;    ///< [s] of every keyframe
    std::vector<Replay> replays_;
    double time_ = 0.0;
    double next_sample_ = 0.0;
    bool sampled_ = false;               ///< the last frame has a value
    std::vector<double> times_;
    std::vector<std::vector<double>> usable_;  ///< [tolerance][sample], frame of the first pose
    std::vector<std::vector<double>> placed_;  ///< the same after placement()
    double error_ = 0.0;                 ///< [m] of the newest pose, online
    double yaw_error_ = 0.0;             ///< [rad]
    double error_sum_ = 0.0;
    double ms_ = 0.0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_LOCALIZATION_H
