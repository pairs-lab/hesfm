/**
 * @file ros_cloud.h
 * @brief Reads the semantic cloud for the mapper node and the mapper nodelet
 * @author Anonymous Authors
 * @date 2026
 */

#ifndef HESFM_ROS_CLOUD_H_
#define HESFM_ROS_CLOUD_H_

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <vector>

#include <Eigen/Geometry>
#include <ros/console.h>
#include <sensor_msgs/PointCloud2.h>

#include "hesfm/types.h"

namespace hesfm {

/**
 * @brief Points of a semantic cloud in the map frame.
 *
 * The fields x, y and z are required. label, uncertainty (the vacuity of the network), rgb and probs (one
 * probability per class of the map) are optional. With probs a point carries its whole opinion. Without
 * them all of its belief goes to the label.
 *
 * @return false if the cloud has no position
 */
inline bool readSemanticCloud(const sensor_msgs::PointCloud2& msg, const Eigen::Affine3d& to_map, int num_classes,
                              const std::unordered_set<int>& traversable, std::vector<SemanticPoint>& points) {
    using Field = sensor_msgs::PointField;
    const Field *fx = nullptr, *fy = nullptr, *fz = nullptr, *label = nullptr, *vacuity = nullptr, *rgb = nullptr, *probs = nullptr;
    for (const Field& f : msg.fields) {
        if      (f.name == "x")           fx = &f;
        else if (f.name == "y")           fy = &f;
        else if (f.name == "z")           fz = &f;
        else if (f.name == "label")       label = &f;
        else if (f.name == "uncertainty") vacuity = &f;
        else if (f.name == "rgb")         rgb = &f;
        else if (f.name == "probs")       probs = &f;
    }
    if (!fx || !fy || !fz) return false;
    if (probs && (probs->datatype != Field::FLOAT32 || static_cast<int>(probs->count) != num_classes)) {
        ROS_WARN_ONCE("The cloud has %u class probabilities, the map has %d classes. Only the labels are used.",
                      probs->count, num_classes);
        probs = nullptr;
    }

    const auto real = [](const uint8_t* at, const Field& f) {
        float v;
        std::memcpy(&v, at + f.offset, sizeof(v));
        return v;
    };
    const auto whole = [](const uint8_t* at, const Field& f) {
        uint32_t v = 0;
        std::memcpy(&v, at + f.offset, f.datatype == Field::UINT16 ? 2 : 4);       // little endian
        return v;
    };
    const size_t n = static_cast<size_t>(msg.width) * msg.height;
    points.reserve(points.size() + n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* at = msg.data.data() + i * msg.point_step;
        const Eigen::Vector3d p(real(at, *fx), real(at, *fy), real(at, *fz));
        const float u = vacuity ? real(at, *vacuity) : 0.3f;
        if (!p.allFinite() || !std::isfinite(u)) continue;
        SemanticPoint q;
        q.position = to_map * p;
        q.depth = p.norm();
        if (label) q.semantic_class = static_cast<int>(whole(at, *label));
        q.uncertainty_semantic = q.uncertainty_total = u;
        q.semantic_confidence = 1.0f - u;
        if (probs) {
            // The mean of a Dirichlet is p = (e + 1) / S with S = K / u, so the evidence is e = p S - 1
            const double S = num_classes / std::clamp<double>(u, 1e-6, 1.0);
            q.evidence.resize(num_classes);
            const uint8_t* first = at + probs->offset;
            for (int c = 0; c < num_classes; ++c) {
                float v;
                std::memcpy(&v, first + c * sizeof(float), sizeof(v));
                q.evidence[c] = std::max(0.0, v * S - 1.0);
            }
        }
        if (rgb) {
            const uint32_t v = whole(at, *rgb);
            q.r = (v >> 16) & 0xFF;
            q.g = (v >> 8) & 0xFF;
            q.b = v & 0xFF;
        }
        q.is_traversable = traversable.count(q.semantic_class) > 0;
        points.push_back(std::move(q));
    }
    return true;
}

}  // namespace hesfm

#endif  // HESFM_ROS_CLOUD_H_
