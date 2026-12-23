/**
 * @file camera.h
 * @brief Simulated depth + semantics camera for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * Frames
 *   body   : x forward, y left, z up. The body pose is the pose the planner
 *            commands (position + yaw at the flight height).
 *   sensor : x along the boresight, y left, z up. The sensor sits at the body
 *            origin and is rotated by the mount pitch about the body y axis;
 *            a positive mount pitch tilts the boresight DOWN.
 *
 * Pixels: (u, v) continuous, u to the right, v down, pixel (i, j) covers
 * [i, i+1) x [j, j+1) and its ray goes through (i + 0.5, j + 0.5). Row-major
 * pixel index = j * width + i.
 *
 * Range vs depth: `range` is the distance along the ray; `depth` is the
 * component along the boresight (what a depth camera reports). The validity
 * gate [range_min, range_max] is on the RANGE, like the planner's frustum.
 *
 * Noise (protocol): sigma_depth = 0.002 + 0.005 z^2 [m] on the depth z, 1 %
 * random dropout, and dropout above 75 deg incidence. Every random number is a
 * hash of (seed, step, frame index, pixel, stream): the result does not depend
 * on the order of evaluation and equal keys give byte-identical frames.
 */

#ifndef HESFM_HELIX_SIM_CAMERA_H
#define HESFM_HELIX_SIM_CAMERA_H

#include "helix_sim/bvh.h"
#include "helix_sim/scene.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <limits>
#include <vector>

namespace helix_sim {

// =============================================================================
// Camera model
// =============================================================================

struct CameraModel {
    int width = 212;
    int height = 120;
    double hfov_deg = 87.0;
    double vfov_deg = 58.0;
    double range_min = 0.4;        ///< [m], along the ray
    double range_max = 4.5;        ///< [m], along the ray
    double mount_pitch_deg = 20.0; ///< boresight tilt, positive = down

    double fx() const;
    double fy() const;
    double cx() const { return 0.5 * width; }
    double cy() const { return 0.5 * height; }
    int numPixels() const { return width * height; }

    /// Rotation taking sensor-frame vectors to the body frame.
    Eigen::Matrix3d mountRotation() const;

    /// Rotation taking sensor-frame vectors to the world frame.
    Eigen::Matrix3d sensorRotation(const Eigen::Isometry3d& body_pose) const;

    /// Unit ray through continuous pixel (u, v), sensor frame.
    Eigen::Vector3d pixelRaySensor(double u, double v) const;

    /// Unit ray through continuous pixel (u, v), world frame.
    Eigen::Vector3d pixelRayWorld(const Eigen::Isometry3d& body_pose, double u, double v) const;

    /// Project a world point. Returns false if it is behind the sensor or
    /// outside the image; u, v, range are filled whenever it is in front.
    bool project(const Eigen::Isometry3d& body_pose, const Eigen::Vector3d& point_world,
                 double& u, double& v, double& range) const;
};

/// Body pose from a position and a yaw about the world z axis [rad].
Eigen::Isometry3d makeBodyPose(double x, double y, double z, double yaw);

// =============================================================================
// Depth noise
// =============================================================================

struct DepthNoiseModel {
    bool enabled = true;             ///< false: every in-range hit is returned exactly
    double sigma_base = 0.002;       ///< [m]
    double sigma_quadratic = 0.005;  ///< [1/m]
    double dropout_probability = 0.01;
    double max_incidence_deg = 75.0; ///< returns above this incidence angle are dropped

    double sigma(double depth) const { return sigma_base + sigma_quadratic * depth * depth; }
};

/// Counter-based random numbers: a pure function of the key.
struct NoiseKey {
    uint64_t seed = 0;
    int64_t step = 0;
    int64_t frame_index = 0;
};

/// Uniform in (0, 1) for (key, pixel, stream).
double hashUniform(const NoiseKey& key, uint64_t pixel, uint64_t stream);

/// Standard normal for (key, pixel) (Box-Muller on streams 0 and 1).
double hashNormal(const NoiseKey& key, uint64_t pixel);

// =============================================================================
// Rendered frame
// =============================================================================

enum class PixelStatus : uint8_t {
    RETURN = 0,              ///< valid noisy depth return
    NO_RETURN = 1,           ///< no surface within range_max: no depth for this pixel
    TOO_CLOSE = 2,           ///< surface nearer than range_min
    DROPOUT_RANDOM = 3,      ///< random dropout
    DROPOUT_INCIDENCE = 4,   ///< incidence angle above the limit
    NOISE_OUT_OF_RANGE = 5,  ///< noise moved the return outside [range_min, range_max]
};

/// One rendered frame. All per-pixel arrays are row-major, size width*height.
struct RenderedFrame {
    int width = 0;
    int height = 0;
    NoiseKey key;

    Eigen::Isometry3d body_pose = Eigen::Isometry3d::Identity();
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();              ///< sensor centre, world
    Eigen::Matrix3d sensor_rotation = Eigen::Matrix3d::Identity(); ///< sensor -> world

    std::vector<Eigen::Vector3f> direction;   ///< unit ray, world

    // ---- noise-free geometry (ground truth; used by the coverage metrics) ----
    std::vector<float> range_true;            ///< +inf if the ray hits nothing
    std::vector<float> depth_true;            ///< along the boresight, +inf if no hit
    std::vector<Eigen::Vector3f> point_true;  ///< hit point, world (undefined if no hit)
    std::vector<int32_t> triangle;            ///< mesh face id, -1 if no hit
    std::vector<float> bary_u;                ///< weight of the face's vertex 1
    std::vector<float> bary_v;                ///< weight of the face's vertex 2
    std::vector<int32_t> vertex;              ///< dominant vertex (largest weight), -1
    std::vector<uint8_t> label;               ///< sun37 of the dominant vertex, 255 ignore / no hit
    std::vector<int32_t> instance;            ///< objectId of the dominant vertex, -1
    std::vector<float> cos_incidence;         ///< |cos| between ray and face normal, 0 if no hit
    std::vector<uint8_t> backface;            ///< 1 if the face is seen from behind
    std::vector<uint8_t> in_range;            ///< 1 if range_true in [range_min, range_max]

    // ---- simulated measurement ----
    std::vector<PixelStatus> status;
    std::vector<float> range_noisy;           ///< NaN unless status == RETURN
    std::vector<Eigen::Vector3f> point_noisy; ///< measured point, world (RETURN only)

    /// Pixels with status RETURN (ascending pixel index).
    std::vector<int32_t> returns;
    /// Pixels with status NO_RETURN (ascending). The free-space layer carves
    /// them free out to range_max only when asked to (carve_no_return).
    std::vector<int32_t> free_rays;
    /// The NO_RETURN pixels whose first mesh hit lies beyond range_max
    /// (ascending; a subset of free_rays). The other NO_RETURN pixels are
    /// rays that leave the mesh. Complete only when the rays were traced
    /// without a range limit (traced_beyond_range); empty when they were
    /// traced to range_max.
    std::vector<int32_t> beyond_range_rays;
    /// The rays were traced without a range limit, so beyond_range_rays and
    /// the rest of free_rays tell the two kinds of NO_RETURN pixel apart.
    bool traced_beyond_range = false;

    // ---- counts ----
    int num_hits = 0;          ///< rays hitting any surface, at any range
    int num_in_range = 0;      ///< noise-free hits with range in [range_min, range_max]
    int num_backface = 0;      ///< back-face hits among the in-range hits
    int num_too_close = 0;
    int num_dropout_random = 0;
    int num_dropout_incidence = 0;
    int num_noise_out_of_range = 0;

    int numPixels() const { return width * height; }
};

struct RenderOptions {
    DepthNoiseModel noise;
    NoiseKey key;
    /// Rays are traced up to this range. The default (infinity) also reports
    /// surfaces beyond range_max in range_true and lists them in
    /// RenderedFrame::beyond_range_rays. Setting it to range_max is faster and
    /// changes nothing inside the valid range.
    double max_trace_range = std::numeric_limits<double>::infinity();
    /// Range [m] along every pixel ray as a real or simulated sensor measured
    /// it (closed loop, FlownFrame::range): it takes the place of the mesh
    /// range in the measurement (NaN: no measurement, a dropout), the noise
    /// model comes on top. The noise-free geometry stays that of the mesh.
    const std::vector<float>* measured_range = nullptr;
    /// Optional BVH traversal counters (profiling), accumulated over the frame.
    BvhStats* bvh_stats = nullptr;
};

// =============================================================================
// Renderer
// =============================================================================

class Renderer {
public:
    /// `scene` and `bvh` must outlive the renderer; `bvh` must be built over
    /// scene.vertices / scene.faces.
    Renderer(const Scene& scene, const Bvh& bvh, const CameraModel& camera);

    const CameraModel& camera() const { return camera_; }

    /// Render one frame from a body pose.
    void render(const Eigen::Isometry3d& body_pose, const RenderOptions& options,
                RenderedFrame& frame) const;

private:
    const Scene& scene_;
    const Bvh& bvh_;
    CameraModel camera_;
    std::vector<Eigen::Vector3d> rays_sensor_;  ///< unit pixel rays, sensor frame
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_CAMERA_H
