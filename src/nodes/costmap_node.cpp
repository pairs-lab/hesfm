/**
 * @file costmap_node.cpp
 * @brief ROS node for generating semantic-aware navigation costmaps
 * @author Anonymous Authors
 * @date 2026
 * 
 * This node generates 2D occupancy grids from the mapper's evidential map,
 * with semantic-aware cost assignment for navigation.
 *
 * Subscriptions:
 *   - evidential_map (sensor_msgs/PointCloud2): the mapper's evidential cloud,
 *     x,y,z,label,confidence,vacuity,conflict,nav_cost. When the cloud carries
 *     nav_cost it is used directly: the functional layer (Sec. III-F) has
 *     already folded semantics, vacuity and conflict into that cost, so
 *     recomputing one from label+confidence here would only make it worse.
 *     A legacy cloud with just label+confidence (or bare x,y,z) still works
 *     through the fallback path, with a warning.
 * 
 * Publications:
 *   - costmap (nav_msgs/OccupancyGrid): Standard navigation costmap
 *   - semantic_costmap (nav_msgs/OccupancyGrid): Semantic-weighted costmap
 *   - traversability_map (nav_msgs/OccupancyGrid): Binary traversability
 */

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/OccupancyGrid.h>
#include <geometry_msgs/TransformStamped.h>
#include <std_srvs/Empty.h>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include <unordered_map>
#include <mutex>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "hesfm/types.h"

namespace {

/// Indices into msg->fields for the layouts this node accepts (-1 = absent).
struct CloudFields {
    int x = -1, y = -1, z = -1;
    int label = -1, confidence = -1;
    int vacuity = -1, conflict = -1, nav_cost = -1;

    bool hasXYZ()      const { return x >= 0 && y >= 0 && z >= 0; }
    bool hasNavCost()  const { return nav_cost >= 0; }
};

CloudFields findFields(const sensor_msgs::PointCloud2& msg) {
    CloudFields f;
    for (size_t i = 0; i < msg.fields.size(); ++i) {
        const std::string& n = msg.fields[i].name;
        const int idx = static_cast<int>(i);
        if      (n == "x")          f.x          = idx;
        else if (n == "y")          f.y          = idx;
        else if (n == "z")          f.z          = idx;
        else if (n == "label")      f.label      = idx;
        else if (n == "confidence") f.confidence = idx;
        else if (n == "vacuity")    f.vacuity    = idx;
        else if (n == "conflict")   f.conflict   = idx;
        else if (n == "nav_cost")   f.nav_cost   = idx;
    }
    return f;
}

/// Read one numeric field as double, honouring its declared datatype.
/// The mapper writes nav_cost as FLOAT32 and label as UINT32, but other
/// publishers pack labels as floats or int8, so do not assume a width.
double readField(const uint8_t* pt, const sensor_msgs::PointField& f) {
    const uint8_t* p = pt + f.offset;
    switch (f.datatype) {
        case sensor_msgs::PointField::INT8:    { int8_t   v; memcpy(&v, p, 1); return static_cast<double>(v); }
        case sensor_msgs::PointField::UINT8:   { uint8_t  v; memcpy(&v, p, 1); return static_cast<double>(v); }
        case sensor_msgs::PointField::INT16:   { int16_t  v; memcpy(&v, p, 2); return static_cast<double>(v); }
        case sensor_msgs::PointField::UINT16:  { uint16_t v; memcpy(&v, p, 2); return static_cast<double>(v); }
        case sensor_msgs::PointField::INT32:   { int32_t  v; memcpy(&v, p, 4); return static_cast<double>(v); }
        case sensor_msgs::PointField::UINT32:  { uint32_t v; memcpy(&v, p, 4); return static_cast<double>(v); }
        case sensor_msgs::PointField::FLOAT32: { float    v; memcpy(&v, p, 4); return static_cast<double>(v); }
        case sensor_msgs::PointField::FLOAT64: { double   v; memcpy(&v, p, 8); return v; }
        default: return 0.0;
    }
}

}  // namespace

/**
 * @brief Costmap Generator Node
 */
class CostmapNode {
public:
    CostmapNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), tf_listener_(tf_buffer_) {
        
        loadParameters();
        initializeCostmap();
        setupSubscribers();
        setupPublishers();
        setupServices();
        setupTimers();
        
        ROS_INFO("Costmap Node initialized");
        ROS_INFO("  Resolution: %.3f m", resolution_);
        ROS_INFO("  Size: %.1f x %.1f m", size_x_, size_y_);
        ROS_INFO("  Height range: [%.2f, %.2f] m", height_min_, height_max_);
    }

private:
    // =========================================================================
    // Initialization
    // =========================================================================
    
    void loadParameters() {
        // Frame IDs
        pnh_.param<std::string>("map_frame", map_frame_, "map");
        pnh_.param<std::string>("robot_frame", robot_frame_, "base_link");
        
        // Map parameters
        pnh_.param("resolution", resolution_, 0.05);
        pnh_.param("size_x", size_x_, 20.0);
        pnh_.param("size_y", size_y_, 20.0);
        pnh_.param("origin_x", origin_x_, -10.0);
        pnh_.param("origin_y", origin_y_, -10.0);
        
        // Height range for projection
        pnh_.param("height_min", height_min_, 0.0);
        pnh_.param("height_max", height_max_, 0.5);
        
        // Inflation
        pnh_.param("inflation_radius", inflation_radius_, 0.3);
        pnh_.param("cost_scaling_factor", cost_scaling_factor_, 10.0);
        
        // Cost values
        pnh_.param("free_cost", free_cost_, 0);
        pnh_.param("unknown_cost", unknown_cost_, -1);
        pnh_.param("obstacle_cost", obstacle_cost_, 100);
        
        // Publish rate
        pnh_.param("publish_rate", publish_rate_, 5.0);

        // Opt-in vacuity gate on the evidential cloud. 1.0 = accept everything,
        // which is the default so the gate is inert unless asked for. Note that
        // evidential vacuity tracks class rarity, so a tight gate here is also
        // a rare-class filter.
        pnh_.param("max_vacuity", max_vacuity_, 1.0);
        
        // Traversable classes (floor, floor_mat)
        std::vector<int> trav_default = {1, 19};
        pnh_.param("traversable_classes", traversable_classes_, trav_default);
        
        // Obstacle classes
        std::vector<int> obs_default = {0, 3, 4, 5, 6, 7, 8, 9, 13, 14, 16, 23, 24, 30, 32, 33, 35};
        pnh_.param("obstacle_classes", obstacle_classes_, obs_default);
        
        // Semantic costs (per class)
        loadSemanticCosts();
    }
    
    void loadSemanticCosts() {
        // Default semantic costs [0-100]
        semantic_costs_.resize(40, 50);  // Default moderate cost
        
        // Free costs (traversable)
        for (int cls : traversable_classes_) {
            if (cls >= 0 && cls < 40) semantic_costs_[cls] = 0;
        }
        
        // High costs (obstacles)
        for (int cls : obstacle_classes_) {
            if (cls >= 0 && cls < 40) semantic_costs_[cls] = 100;
        }
        
        // Medium costs (furniture - can pass near but not through)
        semantic_costs_[2] = 80;   // cabinet
        semantic_costs_[6] = 80;   // table
        semantic_costs_[9] = 70;   // bookshelf
        semantic_costs_[11] = 70;  // counter
        semantic_costs_[14] = 60;  // shelves
        semantic_costs_[16] = 70;  // dresser
        semantic_costs_[28] = 40;  // box
        semantic_costs_[31] = 70;  // night_stand
        semantic_costs_[34] = 30;  // lamp
        semantic_costs_[36] = 30;  // bag
    }
    
    void initializeCostmap() {
        // Compute grid dimensions
        width_ = static_cast<int>(std::ceil(size_x_ / resolution_));
        height_ = static_cast<int>(std::ceil(size_y_ / resolution_));
        
        // Initialize costmap
        costmap_.resize(width_ * height_, unknown_cost_);
        semantic_costmap_.resize(width_ * height_, unknown_cost_);
        
        ROS_INFO("Costmap size: %d x %d cells", width_, height_);
    }
    
    void setupSubscribers() {
        // The mapper's evidential cloud, not "semantic_map": that one carries
        // only x,y,z,rgb, so the label/confidence this node used to look for
        // were never there and every cell fell through to the default cost.
        map_sub_ = nh_.subscribe("evidential_map", 1,
                                  &CostmapNode::mapCallback, this);
        ROS_INFO("Subscribed to: %s", map_sub_.getTopic().c_str());
    }
    
    void setupPublishers() {
        costmap_pub_ = nh_.advertise<nav_msgs::OccupancyGrid>("costmap", 1);
        semantic_costmap_pub_ = nh_.advertise<nav_msgs::OccupancyGrid>(
            "semantic_costmap", 1);
        traversability_pub_ = nh_.advertise<nav_msgs::OccupancyGrid>(
            "traversability_map", 1);
    }
    
    void setupServices() {
        clear_srv_ = nh_.advertiseService("clear_costmap",
                                           &CostmapNode::clearCallback, this);
    }
    
    void setupTimers() {
        publish_timer_ = nh_.createTimer(
            ros::Duration(1.0 / publish_rate_),
            &CostmapNode::publishCallback, this);
    }
    
    // =========================================================================
    // Callbacks
    // =========================================================================
    
    void mapCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);

        // Reset costmaps
        std::fill(costmap_.begin(), costmap_.end(), unknown_cost_);
        std::fill(semantic_costmap_.begin(), semantic_costmap_.end(), unknown_cost_);

        const CloudFields f = findFields(*msg);
        if (!f.hasXYZ()) {
            ROS_WARN_THROTTLE(5.0, "Input cloud has no x/y/z fields — ignoring");
            return;
        }

        // Announce the layout once per distinct field set, so a silent fallback
        // to the legacy path is visible in the log rather than only in the map.
        if (!layout_logged_ || f.hasNavCost() != layout_had_nav_cost_) {
            layout_logged_ = true;
            layout_had_nav_cost_ = f.hasNavCost();
            if (f.hasNavCost()) {
                ROS_INFO("Cloud layout: evidential (nav_cost used directly%s%s)",
                         f.vacuity >= 0 ? ", vacuity" : "",
                         f.conflict >= 0 ? ", conflict" : "");
            } else {
                ROS_WARN("Cloud on %s carries no nav_cost field%s — falling back to "
                         "label+confidence costing. Point this node at the mapper's "
                         "evidential_map for the evidential cost.",
                         map_sub_.getTopic().c_str(),
                         f.label >= 0 ? "" : " and no label either");
            }
        }

        const size_t num_points = static_cast<size_t>(msg->width) * msg->height;
        size_t skipped_vacuity = 0;

        for (size_t i = 0; i < num_points; ++i) {
            const uint8_t* ptr = &msg->data[i * msg->point_step];

            const float x = static_cast<float>(readField(ptr, msg->fields[f.x]));
            const float y = static_cast<float>(readField(ptr, msg->fields[f.y]));
            const float z = static_cast<float>(readField(ptr, msg->fields[f.z]));
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

            // Filter by height
            if (z < height_min_ || z > height_max_) continue;

            // Convert to grid coordinates
            int gx = static_cast<int>(std::floor((x - origin_x_) / resolution_));
            int gy = static_cast<int>(std::floor((y - origin_y_) / resolution_));

            if (gx < 0 || gx >= width_ || gy < 0 || gy >= height_) continue;

            int idx = gy * width_ + gx;

            // --- Evidential fields -------------------------------------------
            int label = 0;
            float confidence = 0.8f;   // legacy default when the field is absent
            float nav_cost = -1.0f;    // -1 = unknown cost

            if (f.label >= 0)
                label = static_cast<int>(readField(ptr, msg->fields[f.label]));
            if (f.confidence >= 0)
                confidence = static_cast<float>(readField(ptr, msg->fields[f.confidence]));
            if (f.hasNavCost())
                nav_cost = static_cast<float>(readField(ptr, msg->fields[f.nav_cost]));

            // Opt-in vacuity gate. Default max_vacuity_ = 1.0 accepts every
            // cell, so no shipped behaviour depends on a threshold we have not
            // measured; raise the bar deliberately if you want one.
            if (f.vacuity >= 0 && max_vacuity_ < 1.0) {
                const double vacuity = readField(ptr, msg->fields[f.vacuity]);
                if (vacuity > max_vacuity_) { ++skipped_vacuity; continue; }
            }

            // Assign costs
            updateCellCost(idx, label, confidence, nav_cost);
        }

        if (skipped_vacuity > 0) {
            ROS_DEBUG_THROTTLE(5.0, "Vacuity gate (> %.3f) dropped %zu/%zu points",
                               max_vacuity_, skipped_vacuity, num_points);
        }

        // Apply inflation
        applyInflation();

        last_update_ = ros::Time::now();
    }

    bool clearCallback(std_srvs::Empty::Request& req,
                       std_srvs::Empty::Response& res) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::fill(costmap_.begin(), costmap_.end(), unknown_cost_);
        std::fill(semantic_costmap_.begin(), semantic_costmap_.end(), unknown_cost_);
        ROS_INFO("Costmap cleared");
        return true;
    }
    
    void publishCallback(const ros::TimerEvent&) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        ros::Time now = ros::Time::now();
        
        // Standard costmap
        if (costmap_pub_.getNumSubscribers() > 0) {
            nav_msgs::OccupancyGrid msg;
            fillOccupancyGridMsg(msg, costmap_, now);
            costmap_pub_.publish(msg);
        }
        
        // Semantic costmap
        if (semantic_costmap_pub_.getNumSubscribers() > 0) {
            nav_msgs::OccupancyGrid msg;
            fillOccupancyGridMsg(msg, semantic_costmap_, now);
            semantic_costmap_pub_.publish(msg);
        }
        
        // Traversability map
        if (traversability_pub_.getNumSubscribers() > 0) {
            std::vector<int8_t> trav_map(costmap_.size());
            for (size_t i = 0; i < costmap_.size(); ++i) {
                if (costmap_[i] == unknown_cost_) {
                    trav_map[i] = -1;
                } else if (costmap_[i] < kObstacleCostThreshold) {
                    trav_map[i] = 0;
                } else {
                    trav_map[i] = 100;
                }
            }
            
            nav_msgs::OccupancyGrid msg;
            fillOccupancyGridMsg(msg, trav_map, now);
            traversability_pub_.publish(msg);
        }
    }
    
    // =========================================================================
    // Cost Computation
    // =========================================================================
    
    /**
     * @brief Fold one projected map point into both costmaps.
     *
     * @param nav_cost The mapper's evidential navigation cost in [0,100], or a
     *        negative value when the cloud does not carry one (or the cell's
     *        cost is still unknown). When it is available it is authoritative:
     *        FunctionalLayer::evidentialCost already combines the semantic
     *        class, vacuity and conflict, so the per-class table below is only
     *        the legacy fallback.
     */
    void updateCellCost(int idx, int label, float confidence, float nav_cost) {
        const bool have_nav_cost = nav_cost >= 0.0f;

        int sem_cost;
        if (have_nav_cost) {
            sem_cost = static_cast<int>(std::lround(nav_cost));
            sem_cost = std::min(std::max(sem_cost, 0), 100);

            // Binary costmap from the evidential cost. The threshold is the one
            // MapCell::isObstacle() and the traversability_map below already
            // use, so all three agree on what counts as blocked. Combined by
            // max over the points projecting into this cell, like the semantic
            // costmap: one blocked point must not be overwritten by a free one
            // that happens to arrive later in the cloud.
            const int8_t binary = static_cast<int8_t>(
                sem_cost >= kObstacleCostThreshold ? obstacle_cost_ : free_cost_);
            if (costmap_[idx] == unknown_cost_ || binary > costmap_[idx]) {
                costmap_[idx] = binary;
            }
        } else {
            // ---- Legacy fallback: label + confidence -------------------------
            bool is_traversable = std::find(traversable_classes_.begin(),
                                             traversable_classes_.end(),
                                             label) != traversable_classes_.end();
            bool is_obstacle = std::find(obstacle_classes_.begin(),
                                          obstacle_classes_.end(),
                                          label) != obstacle_classes_.end();

            if (is_traversable && confidence > 0.3) {
                costmap_[idx] = static_cast<int8_t>(free_cost_);
            } else if (is_obstacle && confidence > 0.3) {
                costmap_[idx] = static_cast<int8_t>(obstacle_cost_);
            } else if (costmap_[idx] == unknown_cost_) {
                // Mark as partially known
                costmap_[idx] = 50;
            }

            if (label < 0 || label >= static_cast<int>(semantic_costs_.size())) return;
            sem_cost = semantic_costs_[label];
            // Weight by confidence
            sem_cost = static_cast<int>(sem_cost * confidence + 50 * (1.0f - confidence));
        }

        // Take max cost over the points projecting into this cell (conservative)
        if (semantic_costmap_[idx] == unknown_cost_ || sem_cost > semantic_costmap_[idx]) {
            semantic_costmap_[idx] = static_cast<int8_t>(sem_cost);
        }
    }

    void applyInflation() {
        if (inflation_radius_ <= 0) return;
        
        int inflation_cells = static_cast<int>(std::ceil(inflation_radius_ / resolution_));
        
        std::vector<int8_t> inflated_costmap = costmap_;
        
        for (int cy = 0; cy < height_; ++cy) {
            for (int cx = 0; cx < width_; ++cx) {
                int cidx = cy * width_ + cx;
                
                if (costmap_[cidx] != obstacle_cost_) continue;
                
                // Inflate around this obstacle cell
                for (int dy = -inflation_cells; dy <= inflation_cells; ++dy) {
                    for (int dx = -inflation_cells; dx <= inflation_cells; ++dx) {
                        int nx = cx + dx;
                        int ny = cy + dy;
                        
                        if (nx < 0 || nx >= width_ || ny < 0 || ny >= height_) continue;
                        
                        int nidx = ny * width_ + nx;
                        
                        // Don't inflate into unknown or already obstacle
                        if (costmap_[nidx] == unknown_cost_ || 
                            costmap_[nidx] == obstacle_cost_) continue;
                        
                        // Compute distance
                        double dist = std::sqrt(dx*dx + dy*dy) * resolution_;
                        
                        if (dist >= inflation_radius_) continue;
                        
                        // Exponential decay cost
                        double decay = std::exp(-cost_scaling_factor_ * 
                                               (dist / inflation_radius_));
                        int inf_cost = static_cast<int>(obstacle_cost_ * decay);
                        
                        inflated_costmap[nidx] = std::max(inflated_costmap[nidx],
                                                           static_cast<int8_t>(inf_cost));
                    }
                }
            }
        }
        
        costmap_ = inflated_costmap;
    }
    
    void fillOccupancyGridMsg(nav_msgs::OccupancyGrid& msg,
                               const std::vector<int8_t>& data,
                               const ros::Time& stamp) {
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        
        msg.info.resolution = resolution_;
        msg.info.width = width_;
        msg.info.height = height_;
        msg.info.origin.position.x = origin_x_;
        msg.info.origin.position.y = origin_y_;
        msg.info.origin.position.z = 0.0;
        msg.info.origin.orientation.w = 1.0;
        
        msg.data = data;
    }
    
    // =========================================================================
    // Member Variables
    // =========================================================================
    
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    
    // TF
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    
    // Subscribers
    ros::Subscriber map_sub_;
    
    // Publishers
    ros::Publisher costmap_pub_;
    ros::Publisher semantic_costmap_pub_;
    ros::Publisher traversability_pub_;
    
    // Services
    ros::ServiceServer clear_srv_;
    
    // Timer
    ros::Timer publish_timer_;
    
    // Costmap data
    std::vector<int8_t> costmap_;
    std::vector<int8_t> semantic_costmap_;
    std::mutex mutex_;
    
    // Parameters
    std::string map_frame_;
    std::string robot_frame_;
    double resolution_;
    double size_x_, size_y_;
    double origin_x_, origin_y_;
    double height_min_, height_max_;
    double inflation_radius_;
    double cost_scaling_factor_;
    int free_cost_, unknown_cost_, obstacle_cost_;
    double publish_rate_;
    double max_vacuity_ = 1.0;
    int width_, height_;
    
    std::vector<int> traversable_classes_;
    std::vector<int> obstacle_classes_;
    std::vector<int> semantic_costs_;
    
    ros::Time last_update_;

    // Cloud-layout logging state (log once, and again if the layout changes)
    bool layout_logged_ = false;
    bool layout_had_nav_cost_ = false;

    /// nav_cost at or above this blocks: matches MapCell::isObstacle()'s default
    /// cost_threshold, so this node, the core and traversability_map agree.
    static constexpr int kObstacleCostThreshold = 50;
};

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) {
    ros::init(argc, argv, "costmap_node");
    
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    
    try {
        CostmapNode node(nh, pnh);
        ros::spin();
    } catch (const std::exception& e) {
        ROS_FATAL("Exception: %s", e.what());
        return 1;
    }
    
    return 0;
}
