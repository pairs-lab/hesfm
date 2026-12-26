/**
 * @file self_calibration.h
 * @brief Camera to LiDAR calibration from the semantic map itself, without labels or targets
 * @author Anonymous Authors
 * @date 2026
 *
 * A wrong calibration puts the belief of the network on the wrong points. Frames that see the same cell of
 * the map from different places then disagree about it. The class measures the share of the belief variance
 * that remains inside the cells of the map, and searches the small correction of the calibration with the
 * lowest share. The LiDAR also sees points that the camera cannot see. They would get the belief of the
 * surface in front of them, so they are left out. One half of the cells serves the search, the other half
 * decides whether its result is better than the given calibration and whether it can be trusted.
 */

#ifndef HESFM_SELF_CALIBRATION_H_
#define HESFM_SELF_CALIBRATION_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace hesfm {

/// Pinhole camera with the lens terms of OpenCV and ROS (k1, k2, p1, p2, k3).
struct CameraModel {
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    std::array<double, 5> lens{{0.0, 0.0, 0.0, 0.0, 0.0}};
    int width = 0, height = 0;

    /// Pixel of a point in the camera frame (x right, y down, z forward). False outside the image.
    bool project(const Eigen::Vector3d& p, double& u, double& v) const;
};

struct SelfCalibrationConfig {
    double cell = 0.1;               ///< size of a map cell in m, finer than the map because near points resolve more
    double min_range = 1.0;          ///< nearest point in m
    double max_range = 25.0;         ///< farthest point in m
    double hidden_angle = 0.4;       ///< a nearer point within this angle in deg may hide a point from the camera, 0 turns the rule off
    int points_per_frame = 1000;     ///< average number of points used per frame
    double max_rotation = 6.0;       ///< limit of the correction about each axis in deg, 0 keeps the rotation
    double max_shift = 0.6;          ///< limit of the correction along each axis in m, 0 keeps the position
    double rotation_step = 0.5;      ///< first step in deg, refined to 40 % and 20 %
    double shift_step = 0.1;         ///< first step in m, refined to 40 % and 20 %
    double shift_scale = 1.0;        ///< a shift of this length doubles the cost, 0 turns the term off
    double check_angle = 2.0;        ///< the share must rise when the camera turns by this angle in deg about any axis
    double min_gain = 0.1;           ///< the given calibration stays unless its share is this much higher than the found one
    double min_rise = 0.02;          ///< smallest relative rise of the share check_angle away from the result
    uint64_t seed = 0;               ///< seed of the random choice of points
};

class SelfCalibration {
public:
    /// Rotation vector in deg about x, y and z of the camera, then the shift in m along them.
    using Correction = Eigen::Matrix<double, 6, 1>;

    struct Result {
        Correction correction = Correction::Zero();                           ///< zero when the given calibration stays
        Eigen::Isometry3d camera_from_lidar = Eigen::Isometry3d::Identity();  ///< corrected calibration
        double before = 1.0;         ///< unexplained share with the given calibration, in the cells of the check
        double after = 1.0;          ///< the same with the corrected calibration
        double rise = 0.0;           ///< smallest relative rise of the share check_angle away from the result
        bool accepted = false;       ///< the minimum is distinct and inside the limits
        int evaluations = 0;
        size_t frames = 0, points = 0, cells = 0;                              ///< used by the search
    };

    SelfCalibration(const CameraModel& camera, const Eigen::Isometry3d& camera_from_lidar,
                    const SelfCalibrationConfig& config = SelfCalibrationConfig());

    /**
     * @brief Adds one image and the scan that belongs to it.
     *
     * @param lidar_points  points in the LiDAR frame at the time of the image. Whole scans are fine, points far
     *                      outside the image are only used to find out what hides what
     * @param map_points    the same points in the map frame. Its origin must be near, coordinates beyond 2^20 cells
     *                      are left out
     * @param beliefs       rows x cols x classes values, row by row. The grid covers the whole image and may be
     *                      coarser than it, a quarter of the resolution is enough
     */
    void addFrame(const std::vector<Eigen::Vector3f>& lidar_points, const std::vector<Eigen::Vector3f>& map_points,
                  const std::vector<float>& beliefs, int rows, int cols);

    size_t frames() const { return grids_.size(); }
    void clear();

    /// Searches the correction of the given calibration.
    Result run(const Correction& start = Correction::Zero());

    /// Ends a search that runs in another thread. The object finds nothing after this.
    void stop() { stop_ = true; }

    /// Share of the belief variance inside the cells of the check for one correction, 0 when all frames agree.
    double unexplained(const Correction& correction);

    static Eigen::Isometry3d toTransform(const Correction& correction);

private:
    struct Seen { int64_t cell; uint64_t order; int32_t frame; Eigen::Vector3f point; };   ///< one point per cell and frame
    struct Grid { int rows, cols; std::vector<Eigen::half> values; };
    struct Cells {                   ///< points of the chosen cells, frame by frame
        std::vector<Eigen::Vector3f> point;
        std::vector<int32_t> frame;
        std::vector<uint32_t> start, member;                                   ///< points of every cell
    };

    std::vector<char> hidden(const std::vector<Eigen::Vector3f>& points) const;    ///< points behind a nearer surface
    bool nearView(const Eigen::Vector3f& point) const;                         ///< the search may turn the point into the image
    void sample();                   ///< chooses cells that at least two frames see, others for the check than for the search
    double share(const Cells& cells, const Correction& correction);
    double cost(const Correction& correction);

    CameraModel camera_;
    Eigen::Isometry3d given_;
    SelfCalibrationConfig config_;
    int classes_ = 0;
    std::vector<Grid> grids_;
    std::vector<Seen> seen_;
    Cells search_, check_;
    bool sampled_ = false;
    std::atomic<bool> stop_{false};
    std::vector<float> values_;                ///< belief at every point, filled by share()
    std::vector<char> inside_;
    int evaluations_ = 0;
};

}  // namespace hesfm

#endif  // HESFM_SELF_CALIBRATION_H_
