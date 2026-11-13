/**
 * @file helix_types.h
 * @brief Types shared by the HELIX object layer and the HELIX planner.
 *
 * The object layer (helix_objects.h) produces HelixLandmark records; the
 * planner (helix_planner.h) consumes them. The ROS message
 * hesfm/ObjectLandmark carries the same fields between the two nodes.
 *
 * Conventions:
 *  - position and position_cov are in the planner's map frame.
 *  - position_cov is the PUBLISHED covariance: the filtered covariance at the
 *    last association plus the growth accumulated since then (odometry drift
 *    since the last sighting). It is what the loop-closure trigger tests.
 *  - All times are seconds on one clock shared by producer and planner
 *    (ROS time online, simulated time offline).
 */

#ifndef HESFM_HELIX_TYPES_H
#define HESFM_HELIX_TYPES_H

#include <Eigen/Core>

#include <cstdint>
#include <vector>

namespace hesfm {

/// Shape primitive of an object landmark (values match hesfm/ObjectLandmark).
enum class HelixShape : uint8_t {
    CUBOID = 0,
    CYLINDER = 1,
    ELLIPSOID = 2,
};

/// One sparse object landmark as seen by the HELIX planner.
struct HelixLandmark {
    uint32_t id = 0;

    /// Landmark position in the map frame [m].
    Eigen::Vector3d position = Eigen::Vector3d::Zero();

    /// Published 3x3 position covariance [m^2], including growth since the
    /// last association. The LC trigger tests max diag > tau_lc.
    Eigen::Matrix3d position_cov = Eigen::Matrix3d::Identity() * 1e-4;

    /// Dominant class and its DST belief mass in [0,1] (-1 if unknown).
    int class_id = -1;
    double class_confidence = 0.0;

    /// DST vacuity m(Theta) of the class belief in [0,1].
    double class_vacuity = 1.0;

    /// Shape primitive and its extents [m] (full side lengths for a cuboid,
    /// (2r, 2r, h) for a cylinder, full axis lengths for an ellipsoid).
    HelixShape shape = HelixShape::ELLIPSOID;
    Eigen::Vector3d dimensions = Eigen::Vector3d::Zero();

    /// Time of the last association [s] and the number of associations.
    double last_seen = 0.0;
    uint32_t num_observations = 0;

    /// True once the landmark passed the producer's confirmation rule.
    /// The planner only plans re-observation for confirmed landmarks.
    bool confirmed = false;

    /// Odometer distance travelled since the last association [m].
    double distance_since_seen = 0.0;
};

using HelixLandmarkList = std::vector<HelixLandmark>;

}  // namespace hesfm

#endif  // HESFM_HELIX_TYPES_H
