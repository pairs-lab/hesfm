/**
 * @file camera.cpp
 * @brief Pinhole camera, depth noise and BVH renderer (see camera.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/camera.h"

#include <cmath>

namespace helix_sim {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

/// splitmix64 finaliser: a bijection on 64-bit words.
inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t frameHash(const NoiseKey& key) {
    uint64_t h = mix64(key.seed);
    h = mix64(h + static_cast<uint64_t>(key.step));
    h = mix64(h + static_cast<uint64_t>(key.frame_index));
    return h;
}

inline double uniformFromFrameHash(uint64_t frame_hash, uint64_t pixel, uint64_t stream) {
    uint64_t h = mix64(frame_hash + pixel);
    h = mix64(h + stream);
    // 53 random bits, shifted by half a step: strictly inside (0, 1).
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

inline double normalFromFrameHash(uint64_t frame_hash, uint64_t pixel) {
    const double u1 = uniformFromFrameHash(frame_hash, pixel, 0);
    const double u2 = uniformFromFrameHash(frame_hash, pixel, 1);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

constexpr uint64_t kDropoutStream = 2;

}  // namespace

// =============================================================================
// Camera model
// =============================================================================

double CameraModel::fx() const {
    return 0.5 * width / std::tan(0.5 * hfov_deg * kDegToRad);
}

double CameraModel::fy() const {
    return 0.5 * height / std::tan(0.5 * vfov_deg * kDegToRad);
}

Eigen::Matrix3d CameraModel::mountRotation() const {
    // A positive rotation about +y takes +x towards -z: boresight down.
    return Eigen::AngleAxisd(mount_pitch_deg * kDegToRad, Eigen::Vector3d::UnitY())
        .toRotationMatrix();
}

Eigen::Matrix3d CameraModel::sensorRotation(const Eigen::Isometry3d& body_pose) const {
    return body_pose.linear() * mountRotation();
}

Eigen::Vector3d CameraModel::pixelRaySensor(double u, double v) const {
    return Eigen::Vector3d(1.0, -(u - cx()) / fx(), -(v - cy()) / fy()).normalized();
}

Eigen::Vector3d CameraModel::pixelRayWorld(const Eigen::Isometry3d& body_pose, double u,
                                           double v) const {
    return sensorRotation(body_pose) * pixelRaySensor(u, v);
}

bool CameraModel::project(const Eigen::Isometry3d& body_pose, const Eigen::Vector3d& point_world,
                          double& u, double& v, double& range) const {
    const Eigen::Vector3d p =
        sensorRotation(body_pose).transpose() * (point_world - body_pose.translation());
    if (!(p.x() > 0.0)) {
        return false;
    }
    u = cx() - fx() * p.y() / p.x();
    v = cy() - fy() * p.z() / p.x();
    range = p.norm();
    return u >= 0.0 && u < static_cast<double>(width) && v >= 0.0 &&
           v < static_cast<double>(height);
}

Eigen::Isometry3d makeBodyPose(double x, double y, double z, double yaw) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    pose.translation() = Eigen::Vector3d(x, y, z);
    return pose;
}

// =============================================================================
// Noise
// =============================================================================

double hashUniform(const NoiseKey& key, uint64_t pixel, uint64_t stream) {
    return uniformFromFrameHash(frameHash(key), pixel, stream);
}

double hashNormal(const NoiseKey& key, uint64_t pixel) {
    return normalFromFrameHash(frameHash(key), pixel);
}

// =============================================================================
// Renderer
// =============================================================================

Renderer::Renderer(const Scene& scene, const Bvh& bvh, const CameraModel& camera)
    : scene_(scene), bvh_(bvh), camera_(camera) {
    rays_sensor_.resize(static_cast<std::size_t>(camera_.numPixels()));
    for (int j = 0; j < camera_.height; ++j) {
        for (int i = 0; i < camera_.width; ++i) {
            rays_sensor_[static_cast<std::size_t>(j) * camera_.width + i] =
                camera_.pixelRaySensor(i + 0.5, j + 0.5);
        }
    }
}

void Renderer::render(const Eigen::Isometry3d& body_pose, const RenderOptions& options,
                      RenderedFrame& frame) const {
    const std::size_t n = static_cast<std::size_t>(camera_.numPixels());
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    frame.width = camera_.width;
    frame.height = camera_.height;
    frame.key = options.key;
    frame.body_pose = body_pose;
    frame.origin = body_pose.translation();
    frame.sensor_rotation = camera_.sensorRotation(body_pose);

    frame.direction.assign(n, Eigen::Vector3f::Zero());
    frame.range_true.assign(n, inf);
    frame.depth_true.assign(n, inf);
    frame.point_true.assign(n, Eigen::Vector3f::Zero());
    frame.triangle.assign(n, -1);
    frame.bary_u.assign(n, 0.0f);
    frame.bary_v.assign(n, 0.0f);
    frame.vertex.assign(n, -1);
    frame.label.assign(n, kIgnoreLabel);
    frame.instance.assign(n, -1);
    frame.cos_incidence.assign(n, 0.0f);
    frame.backface.assign(n, 0);
    frame.in_range.assign(n, 0);
    frame.status.assign(n, PixelStatus::NO_RETURN);
    frame.range_noisy.assign(n, nan);
    frame.point_noisy.assign(n, Eigen::Vector3f::Zero());
    frame.returns.clear();
    frame.free_rays.clear();
    frame.beyond_range_rays.clear();
    // Only an unlimited trace finds every mesh hit beyond range_max.
    frame.traced_beyond_range = std::isinf(options.max_trace_range) && options.max_trace_range > 0.0;
    frame.num_hits = 0;
    frame.num_in_range = 0;
    frame.num_backface = 0;
    frame.num_too_close = 0;
    frame.num_dropout_random = 0;
    frame.num_dropout_incidence = 0;
    frame.num_noise_out_of_range = 0;

    const Eigen::Vector3d origin = frame.origin;
    const Eigen::Matrix3d rotation = frame.sensor_rotation;
    const DepthNoiseModel& noise = options.noise;
    const double cos_limit = std::cos(noise.max_incidence_deg * kDegToRad);
    const uint64_t frame_hash = frameHash(options.key);
    const bool have_labels = scene_.vertex_sun37.size() == scene_.vertices.size();
    const bool have_instances = scene_.vertex_instance.size() == scene_.vertices.size();
    const std::vector<float>* measured =
        options.measured_range != nullptr && options.measured_range->size() == n
            ? options.measured_range
            : nullptr;

    for (std::size_t p = 0; p < n; ++p) {
        const Eigen::Vector3d& ray_sensor = rays_sensor_[p];
        const Eigen::Vector3d dir = rotation * ray_sensor;
        frame.direction[p] = dir.cast<float>();

        const RayHit hit =
            bvh_.closestHit(origin, dir, options.max_trace_range, 0.0, options.bvh_stats);
        if (!hit.valid()) {
            frame.free_rays.push_back(static_cast<int32_t>(p));
            continue;
        }
        ++frame.num_hits;

        // ---- noise-free geometry ----
        const double range = hit.t;
        const double cos_boresight = ray_sensor.x();  // > 0 for every pixel
        const double depth = range * cos_boresight;
        frame.range_true[p] = static_cast<float>(range);
        frame.depth_true[p] = static_cast<float>(depth);
        frame.point_true[p] = (origin + range * dir).cast<float>();
        frame.triangle[p] = hit.tri;
        frame.bary_u[p] = static_cast<float>(hit.u);
        frame.bary_v[p] = static_cast<float>(hit.v);
        frame.backface[p] = hit.backface ? 1 : 0;

        const double w0 = 1.0 - hit.u - hit.v;
        int corner = 0;
        double best_weight = w0;
        if (hit.u > best_weight) {
            corner = 1;
            best_weight = hit.u;
        }
        if (hit.v > best_weight) {
            corner = 2;
        }
        const int32_t vertex = scene_.faces[static_cast<std::size_t>(hit.tri)][corner];
        frame.vertex[p] = vertex;
        if (have_labels) {
            frame.label[p] = scene_.vertex_sun37[static_cast<std::size_t>(vertex)];
        }
        if (have_instances) {
            frame.instance[p] = scene_.vertex_instance[static_cast<std::size_t>(vertex)];
        }
        const double cos_incidence = std::fabs(dir.dot(bvh_.triangleNormal(hit.tri)));
        frame.cos_incidence[p] = static_cast<float>(cos_incidence);

        if (range >= camera_.range_min && range <= camera_.range_max) {
            frame.in_range[p] = 1;
            ++frame.num_in_range;
            frame.num_backface += hit.backface ? 1 : 0;
        }

        // ---- simulated measurement ----
        const double sensed = measured != nullptr ? static_cast<double>((*measured)[p]) : range;
        if (std::isnan(sensed)) {
            frame.status[p] = PixelStatus::DROPOUT_RANDOM;
            ++frame.num_dropout_random;
            continue;
        }
        if (sensed > camera_.range_max) {
            frame.free_rays.push_back(static_cast<int32_t>(p));  // status stays NO_RETURN
            frame.beyond_range_rays.push_back(static_cast<int32_t>(p));
            continue;
        }
        if (sensed < camera_.range_min) {
            frame.status[p] = PixelStatus::TOO_CLOSE;
            ++frame.num_too_close;
            continue;
        }

        double range_noisy = sensed;
        if (noise.enabled) {
            if (cos_incidence < cos_limit) {
                frame.status[p] = PixelStatus::DROPOUT_INCIDENCE;
                ++frame.num_dropout_incidence;
                continue;
            }
            if (uniformFromFrameHash(frame_hash, p, kDropoutStream) < noise.dropout_probability) {
                frame.status[p] = PixelStatus::DROPOUT_RANDOM;
                ++frame.num_dropout_random;
                continue;
            }
            const double sensed_depth = measured != nullptr ? sensed * cos_boresight : depth;
            const double depth_noisy =
                sensed_depth + noise.sigma(sensed_depth) * normalFromFrameHash(frame_hash, p);
            range_noisy = depth_noisy / cos_boresight;
            if (!(range_noisy >= camera_.range_min && range_noisy <= camera_.range_max)) {
                frame.status[p] = PixelStatus::NOISE_OUT_OF_RANGE;
                ++frame.num_noise_out_of_range;
                continue;
            }
        }
        frame.status[p] = PixelStatus::RETURN;
        frame.range_noisy[p] = static_cast<float>(range_noisy);
        frame.point_noisy[p] = (origin + range_noisy * dir).cast<float>();
        frame.returns.push_back(static_cast<int32_t>(p));
    }
}

}  // namespace helix_sim
