/**
 * @file ros_corridor_markers.h
 * @brief Shared RViz marker construction for affordance corridors (Sec. III-F).
 * @author Anonymous Authors
 * @date 2026
 *
 * hesfm_mapper_node and hesfm_mapper_nodelet both publish the tractography
 * corridors on the same topic, with the same marker format. Keeping the marker
 * construction here is what stops the two deployments from drifting apart, the
 * way the corridor publisher itself did.
 */

#ifndef HESFM_ROS_CORRIDOR_MARKERS_H_
#define HESFM_ROS_CORRIDOR_MARKERS_H_

#include <ros/time.h>
#include <ros/duration.h>
#include <geometry_msgs/Point.h>
#include <std_msgs/ColorRGBA.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <algorithm>
#include <string>
#include <vector>

#include "hesfm/types.h"

namespace hesfm {

/// Topic the corridors are published on, by both the node and the nodelet.
inline constexpr const char* kCorridorTopic = "affordance_corridors";
/// Marker namespace, also the RViz display name.
inline constexpr const char* kCorridorMarkerNs = "affordance_corridors";
/// Line-width clamp [m]: thin corridors stay visible, wide ones stay readable.
inline constexpr double kCorridorLineWidthMin = 0.05;
inline constexpr double kCorridorLineWidthMax = 1.0;

/**
 * @brief Build the MarkerArray for a set of traced corridors.
 *
 * One LINE_STRIP per valid corridor, preceded by a DELETEALL so stale strips
 * from a previous tick do not linger. Line width follows the mean corridor
 * diameter (2 * mean half-width, clamped); per-vertex colour encodes the
 * sample confidence c(s_k) = 1 - u - delta (green = confident, red = uncertain).
 *
 * Marker ids are the index into @p corridors, so an invalid corridor leaves a
 * hole rather than shifting the ids of the ones after it.
 *
 * @param corridors Traced corridors; invalid ones (< 2 samples) are skipped.
 * @param frame_id  Frame the centerlines are expressed in (the map frame).
 * @param stamp     Header stamp shared by every marker in the array.
 * @param lifetime  Marker lifetime; callers pass 2 / map_publish_rate.
 */
inline visualization_msgs::MarkerArray buildCorridorMarkers(
    const std::vector<Corridor>& corridors,
    const std::string& frame_id,
    const ros::Time& stamp,
    const ros::Duration& lifetime) {

    visualization_msgs::MarkerArray markers;
    markers.markers.reserve(corridors.size() + 1);

    visualization_msgs::Marker delete_marker;
    delete_marker.action = visualization_msgs::Marker::DELETEALL;
    markers.markers.push_back(delete_marker);

    for (size_t i = 0; i < corridors.size(); ++i) {
        const Corridor& c = corridors[i];
        if (!c.isValid()) continue;

        visualization_msgs::Marker line;
        line.header.frame_id = frame_id;
        line.header.stamp    = stamp;
        line.ns              = kCorridorMarkerNs;
        line.id              = static_cast<int>(i);
        line.type            = visualization_msgs::Marker::LINE_STRIP;
        line.action          = visualization_msgs::Marker::ADD;
        line.pose.orientation.w = 1.0;

        // Line width = mean corridor diameter (clamped for visibility).
        // CorridorExtractor pushes centerline/half_width/confidence together,
        // so half_width is non-empty whenever the corridor is valid; the guard
        // only protects a hand-built Corridor from dividing by zero.
        double mean_hw = 0.0;
        if (!c.half_width.empty()) {
            for (double w : c.half_width) mean_hw += w;
            mean_hw /= static_cast<double>(c.half_width.size());
        }
        line.scale.x = std::clamp(2.0 * mean_hw,
                                  kCorridorLineWidthMin, kCorridorLineWidthMax);

        line.points.reserve(c.centerline.size());
        line.colors.reserve(c.centerline.size());
        for (size_t k = 0; k < c.centerline.size(); ++k) {
            geometry_msgs::Point p;
            p.x = c.centerline[k].x();
            p.y = c.centerline[k].y();
            p.z = c.centerline[k].z();
            line.points.push_back(p);

            std_msgs::ColorRGBA col;
            const float conf = (k < c.confidence.size())
                                   ? static_cast<float>(c.confidence[k]) : 0.0f;
            col.r = 1.0f - conf;
            col.g = conf;
            col.b = 0.0f;
            col.a = 0.9f;
            line.colors.push_back(col);
        }

        line.lifetime = lifetime;
        markers.markers.push_back(line);
    }

    return markers;
}

}  // namespace hesfm

#endif  // HESFM_ROS_CORRIDOR_MARKERS_H_
