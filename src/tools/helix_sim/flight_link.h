/**
 * @file flight_link.h
 * @brief Closed loop: a vehicle flies the motions of an episode instead of
 *        the simulated clock.
 * @author Anonymous Authors
 * @date 2026
 *
 * The executor keeps its goals, paths, budgets and records. With a FlightLink
 * (Executor::setFlightLink) every motion - the turns of the start panorama,
 * the paths to the goals, the fallback rotations - goes to the link, and the
 * answer replaces the motion of the clock: the frames the vehicle recorded at
 * the ticks of the mission clock (camera pose, and the measured range of
 * every pixel), the duration, the flown length and the pose at the end. The
 * mission clock runs only while a motion is flown; the vehicle hovers while
 * the planner computes. A link needs frames in time
 * (ExecutorConfig::frame_period > 0).
 *
 * FolderFlightLink exchanges files with the process that commands the vehicle
 * (scripts/flight/helix_flight_node.py), so the benchmark needs no ROS:
 *   session.json        camera model and frame period, once
 *   motion_<n>.json     request, written under another name and renamed
 *   flown_<n>.bin       ranges [m], float32, frames x height x width (NaN: no
 *                       measurement, inf: nothing within the camera's reach)
 *   flown_<n>.json      answer, renamed last
 */

#ifndef HESFM_HELIX_SIM_FLIGHT_LINK_H
#define HESFM_HELIX_SIM_FLIGHT_LINK_H

#include "helix_sim/camera.h"
#include "helix_sim/episode.h"

#include <Eigen/Geometry>

#include <string>
#include <vector>

namespace helix_sim {

struct FlightRequest {
    /// "start" (go to the start pose, one frame there), "turn" (on the spot)
    /// or "path".
    std::string kind;
    /// World xy; the first one is where the executor believes the vehicle is,
    /// the last one the goal. One entry for "start" and "turn".
    std::vector<Eigen::Vector2d> waypoints;
    double z = 0.0;           ///< [m]
    double yaw_from = 0.0;    ///< [rad]
    double turn = 0.0;        ///< [rad] signed; the end yaw is yaw_from + turn
    double start_time = 0.0;  ///< [s] mission clock at the command
    double max_time = 0.0;    ///< [s] left of the mission (infinity: no budget)
    double model_time = 0.0;  ///< [s] duration on the simulated clock (for the log)
};

struct FlownFrame {
    double time = 0.0;  ///< [s] from the start of the motion
    double arc = 0.0;   ///< [m] flown since the start of the motion
    /// Camera position and attitude of the vehicle (the mount pitch of the
    /// camera is not part of it, as everywhere in the simulator).
    Eigen::Isometry3d body_pose = Eigen::Isometry3d::Identity();
    /// Along the ray of every pixel, row-major; empty: use the rendered range.
    std::vector<float> range;
};

struct FlownMotion {
    std::vector<FlownFrame> frames;  ///< at the ticks of the mission clock, in order
    double duration = 0.0;           ///< [s]
    double length = 0.0;             ///< [m]
    double turn = 0.0;               ///< [rad] absolute
    RobotPose end;
};

class FlightLink {
public:
    virtual ~FlightLink() = default;
    /// Fly one motion. False (and `error`) when the vehicle could not.
    virtual bool fly(const FlightRequest& request, FlownMotion& flown, std::string* error) = 0;
};

class FolderFlightLink : public FlightLink {
public:
    /// `timeout_s`: real seconds to wait for one answer.
    FolderFlightLink(const std::string& folder, const CameraModel& camera, double frame_period,
                     double timeout_s = 600.0);

    /// Remove the files of an earlier episode and write session.json.
    bool open(std::string* error = nullptr);

    bool fly(const FlightRequest& request, FlownMotion& flown, std::string* error) override;

private:
    std::string folder_;
    CameraModel camera_;
    double frame_period_;
    double timeout_s_;
    int count_ = 0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_FLIGHT_LINK_H
