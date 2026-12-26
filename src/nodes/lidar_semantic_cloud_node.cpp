/**
 * @file lidar_semantic_cloud_node.cpp
 * @brief Gives every LiDAR point the opinion of the network and calibrates the camera on the way
 * @author Anonymous Authors
 * @date 2026
 *
 * Subscriptions:
 *   - ~cloud_topic                 (sensor_msgs/PointCloud2): scan, compensated for the motion of the sensor
 *   - ~camera_info_topic           (sensor_msgs/CameraInfo): K and D of a raw image, P with ~rectified set
 *   - /hesfm/semantic_probs        (sensor_msgs/Image, 32FC<K>): class probabilities of every pixel
 *   - /hesfm/semantic_uncertainty  (sensor_msgs/Image, 32FC1): vacuity of every pixel
 *
 * Publications:
 *   - /hesfm/semantic_cloud        (sensor_msgs/PointCloud2): x, y, z, rgb, label, confidence, uncertainty and probs
 *   - ~calibration                 (geometry_msgs/TransformStamped, latched): the calibration in use, LiDAR to camera
 *
 * The calibration comes from tf. With ~self_calibration/enabled the node keeps one frame per ~self_calibration/spacing
 * (1 m). After ~self_calibration/frames of them (100) it searches the correction that makes the map agree with itself,
 * see self_calibration.h. The cloud goes on meanwhile. A result that fails its own check is not used, and the node
 * collects new frames. Fewer frames are not reliable. A map that was built with a wrong calibration can be cleared with
 * the service reset_map of the mapper.
 */

#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/TransformStamped.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf2_eigen/tf2_eigen.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hesfm/self_calibration.h"

namespace {

Eigen::Isometry3d toIsometry(const geometry_msgs::TransformStamped& t) {
    return Eigen::Isometry3d(tf2::transformToEigen(t).matrix());
}

sensor_msgs::PointField field(const std::string& name, uint32_t offset, uint8_t type, uint32_t count = 1) {
    sensor_msgs::PointField f;
    f.name = name;
    f.offset = offset;
    f.datatype = type;
    f.count = count;
    return f;
}

/// Points of a scan. False when it has no float fields x, y and z.
bool readPoints(const sensor_msgs::PointCloud2& cloud, std::vector<Eigen::Vector3f>& points) {
    const sensor_msgs::PointField* xyz[3] = {nullptr, nullptr, nullptr};
    for (const auto& f : cloud.fields)
        for (int a = 0; a < 3; ++a)
            if (f.name == std::string(1, "xyz"[a]) && f.datatype == sensor_msgs::PointField::FLOAT32 &&
                f.offset + 4 <= cloud.point_step) xyz[a] = &f;
    if (!xyz[0] || !xyz[1] || !xyz[2]) return false;
    if (cloud.data.size() < static_cast<size_t>(cloud.height) * cloud.row_step ||
        cloud.row_step < static_cast<size_t>(cloud.width) * cloud.point_step) return false;
    points.resize(static_cast<size_t>(cloud.width) * cloud.height);
    for (size_t i = 0; i < points.size(); ++i) {
        const uint8_t* at = &cloud.data[(i / cloud.width) * cloud.row_step + (i % cloud.width) * cloud.point_step];
        for (int a = 0; a < 3; ++a) std::memcpy(&points[i][a], at + xyz[a]->offset, 4);
    }
    return true;
}

}  // namespace

class LidarSemanticCloudNode {
public:
    LidarSemanticCloudNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) : listener_(tf_) {
        const std::string cloud_topic = pnh.param<std::string>("cloud_topic", "/lidar/points");
        const std::string info_topic = pnh.param<std::string>("camera_info_topic", "/camera/color/camera_info");
        map_frame_ = pnh.param<std::string>("map_frame", "map");
        min_range_ = pnh.param("min_range", 0.3);
        max_range_ = pnh.param("max_range", 30.0);
        threshold_ = pnh.param("uncertainty_threshold", 1.0);
        rectified_ = pnh.param("rectified", false);

        calibrate_ = pnh.param("self_calibration/enabled", true);
        frames_ = pnh.param("self_calibration/frames", 100);
        spacing_ = pnh.param("self_calibration/spacing", 1.0);
        threads_ = pnh.param("self_calibration/threads", 2);
        config_.cell = pnh.param("self_calibration/cell", config_.cell);
        config_.max_rotation = pnh.param("self_calibration/max_rotation", config_.max_rotation);
        config_.max_shift = pnh.param("self_calibration/max_shift", config_.max_shift);
        config_.min_gain = pnh.param("self_calibration/min_gain", config_.min_gain);
        config_.min_rise = pnh.param("self_calibration/min_rise", config_.min_rise);

        cloud_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/hesfm/semantic_cloud", 2);
        calibration_pub_ = pnh.advertise<geometry_msgs::TransformStamped>("calibration", 1, true);
        info_sub_ = nh.subscribe(info_topic, 1, &LidarSemanticCloudNode::onInfo, this);
        const int queue = pnh.param("queue_size", 10);
        cloud_sub_.subscribe(nh, cloud_topic, queue);
        probs_sub_.subscribe(nh, "/hesfm/semantic_probs", queue);
        vacuity_sub_.subscribe(nh, "/hesfm/semantic_uncertainty", queue);
        sync_ = std::make_unique<message_filters::Synchronizer<Policy>>(Policy(queue), cloud_sub_, probs_sub_, vacuity_sub_);
        sync_->setMaxIntervalDuration(ros::Duration(pnh.param("approx_sync_slop", 0.05)));
        sync_->registerCallback(&LidarSemanticCloudNode::onFrame, this);
    }

    ~LidarSemanticCloudNode() {
        if (calibration_) calibration_->stop();
        if (search_.joinable()) search_.join();
    }

private:
    using Policy = message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2, sensor_msgs::Image, sensor_msgs::Image>;

    void onInfo(const sensor_msgs::CameraInfo::ConstPtr& msg) {
        hesfm::CameraModel camera;
        camera.fx = rectified_ ? msg->P[0] : msg->K[0];
        camera.fy = rectified_ ? msg->P[5] : msg->K[4];
        camera.cx = rectified_ ? msg->P[2] : msg->K[2];
        camera.cy = rectified_ ? msg->P[6] : msg->K[5];
        camera.width = static_cast<int>(msg->width);
        camera.height = static_cast<int>(msg->height);
        if (!(camera.fx > 0.0 && camera.fy > 0.0 && camera.width > 0 && camera.height > 0)) {
            ROS_WARN_THROTTLE(5.0, "[lidar cloud] the camera info has no intrinsics");
            return;
        }
        const std::string& model = msg->distortion_model;
        bool known = rectified_ || model.empty() || model == "plumb_bob" || model == "rational_polynomial";
        for (size_t i = 0; i < msg->D.size() && !rectified_; ++i) {
            if (i < camera.lens.size()) camera.lens[i] = msg->D[i];
            else known = known && msg->D[i] == 0.0;
        }
        if (!known) {
            ROS_ERROR_THROTTLE(5.0, "[lidar cloud] only a lens with k1, k2, p1, p2 and k3 is supported, rectify the image and set ~rectified");
            return;
        }
        camera_ = camera;
    }

    void onFrame(const sensor_msgs::PointCloud2::ConstPtr& cloud, const sensor_msgs::Image::ConstPtr& probs_msg,
                 const sensor_msgs::Image::ConstPtr& vacuity_msg) {
        if (camera_.width <= 0) {
            ROS_WARN_THROTTLE(5.0, "[lidar cloud] waiting for the camera intrinsics");
            return;
        }
        const std::string &lidar = cloud->header.frame_id, &camera = probs_msg->header.frame_id;
        Eigen::Isometry3d map_from_lidar, to_image;                             // to_image: LiDAR at the scan to LiDAR at the image
        try {
            if (!given_) {
                given_ = std::make_unique<Eigen::Isometry3d>(toIsometry(tf_.lookupTransform(camera, lidar, ros::Time(0), ros::Duration(0.5))));
                use(*given_, camera, lidar);
            }
            const ros::Duration wait(0.1);
            map_from_lidar = toIsometry(tf_.lookupTransform(map_frame_, lidar, cloud->header.stamp, wait));
            to_image = toIsometry(tf_.lookupTransform(lidar, probs_msg->header.stamp, lidar, cloud->header.stamp, map_frame_, wait));
        } catch (const tf2::TransformException& e) {
            ROS_WARN_THROTTLE(5.0, "[lidar cloud] frame left out, %s", e.what());
            return;
        }
        cv::Mat probs, vacuity;
        try {
            probs = cv_bridge::toCvShare(probs_msg)->image;
            vacuity = cv_bridge::toCvShare(vacuity_msg)->image;
        } catch (const cv_bridge::Exception& e) {
            ROS_ERROR_THROTTLE(5.0, "[lidar cloud] %s", e.what());
            return;
        }
        if (probs.depth() != CV_32F || vacuity.type() != CV_32FC1 || probs.size() != vacuity.size()) {
            ROS_ERROR_THROTTLE(5.0, "[lidar cloud] needs probabilities and uncertainty as float images of the same size");
            return;
        }
        std::vector<Eigen::Vector3f> points;
        if (!readPoints(*cloud, points)) {
            ROS_ERROR_THROTTLE(5.0, "[lidar cloud] the scan needs the float fields x, y and z");
            return;
        }
        if (state_ == kFound) finish(camera, lidar);
        publish(cloud->header, points, probs, vacuity, to_image);
        if (calibrate_ && state_ == kCollecting) collect(points, probs, vacuity, to_image, map_from_lidar);
    }

    /// Pixel of the opinion image that shows a point given in the LiDAR frame at the time of the image.
    bool look(const Eigen::Vector3d& p, const cv::Mat& image, int& row, int& col) const {
        double u, v;
        if (!camera_.project(camera_from_lidar_ * p, u, v)) return false;
        col = std::min(static_cast<int>((u + 0.5) * image.cols / camera_.width), image.cols - 1);          // whole numbers are pixel centers
        row = std::min(static_cast<int>((v + 0.5) * image.rows / camera_.height), image.rows - 1);
        return true;
    }

    void publish(const std_msgs::Header& header, const std::vector<Eigen::Vector3f>& points, const cv::Mat& probs,
                 const cv::Mat& vacuity, const Eigen::Isometry3d& to_image) {
        using sensor_msgs::PointField;
        const int K = probs.channels();
        sensor_msgs::PointCloud2 out;
        out.header = header;
        out.height = 1;
        out.is_dense = true;
        out.fields = {field("x", 0, PointField::FLOAT32),           field("y", 4, PointField::FLOAT32),
                      field("z", 8, PointField::FLOAT32),           field("rgb", 12, PointField::UINT32),
                      field("label", 16, PointField::UINT32),       field("confidence", 20, PointField::FLOAT32),
                      field("uncertainty", 24, PointField::FLOAT32), field("probs", 28, PointField::FLOAT32, K)};
        out.point_step = 28 + 4 * K;
        out.data.resize(points.size() * out.point_step);
        uint8_t* at = out.data.data();
        for (const Eigen::Vector3f& p : points) {
            const double range = p.norm();
            int row, col;
            if (!(range > min_range_ && range < max_range_) || !look(to_image * p.cast<double>(), probs, row, col)) continue;
            const float u = vacuity.at<float>(row, col);
            if (!(u <= threshold_)) continue;
            const float* opinion = probs.ptr<float>(row) + static_cast<size_t>(col) * K;
            const uint32_t label = static_cast<uint32_t>(std::max_element(opinion, opinion + K) - opinion);
            const uint32_t rgb = (label * 2654435761u) & 0xFFFFFFu;                                       // a color per class
            const float trust[2] = {opinion[label], u};
            std::memcpy(at, p.data(), 12);
            std::memcpy(at + 12, &rgb, 4);
            std::memcpy(at + 16, &label, 4);
            std::memcpy(at + 20, trust, 8);
            std::memcpy(at + 28, opinion, 4 * K);
            at += out.point_step;
        }
        out.data.resize(at - out.data.data());
        out.width = static_cast<uint32_t>(out.data.size() / out.point_step);
        out.row_step = static_cast<uint32_t>(out.data.size());
        cloud_pub_.publish(out);
    }

    /// Keeps a frame for the calibration when the LiDAR has moved on, and starts the search when there are enough.
    void collect(const std::vector<Eigen::Vector3f>& points, const cv::Mat& probs, const cv::Mat& vacuity,
                 const Eigen::Isometry3d& to_image, const Eigen::Isometry3d& map_from_lidar) {
        const int K = probs.channels();
        if (!calibration_ || K != classes_) calibration_ = std::make_unique<hesfm::SelfCalibration>(camera_, *given_, config_);
        classes_ = K;                                                           // another network starts a new collection
        if (calibration_->frames() > 0 && (map_from_lidar.translation() - last_).norm() < spacing_) return;
        last_ = map_from_lidar.translation();

        std::vector<Eigen::Vector3f> seen, map_points;
        for (const Eigen::Vector3f& p : points) {
            if (!p.allFinite()) continue;
            seen.push_back((to_image * p.cast<double>()).cast<float>());
            map_points.push_back((map_from_lidar * p.cast<double>()).cast<float>());
        }
        // Belief b = p - u / K, averaged over blocks of about 4 x 4 pixels
        const int rows = (probs.rows + 3) / 4, cols = (probs.cols + 3) / 4;
        std::vector<float> beliefs(static_cast<size_t>(rows) * cols * K, 0.0f), count(static_cast<size_t>(rows) * cols, 0.0f);
        for (int v = 0; v < probs.rows; ++v) {
            for (int u = 0; u < probs.cols; ++u) {
                const size_t block = static_cast<size_t>(v * rows / probs.rows) * cols + u * cols / probs.cols;
                const float* opinion = probs.ptr<float>(v) + static_cast<size_t>(u) * K;
                const float base = vacuity.at<float>(v, u) / K;
                for (int k = 0; k < K; ++k) beliefs[block * K + k] += std::max(0.0f, opinion[k] - base);
                count[block] += 1.0f;
            }
        }
        for (size_t i = 0; i < beliefs.size(); ++i) beliefs[i] /= count[i / K];
        calibration_->addFrame(seen, map_points, beliefs, rows, cols);

        if (static_cast<int>(calibration_->frames()) < frames_) return;
        ROS_INFO("[lidar cloud] searching the calibration with %zu frames", calibration_->frames());
        state_ = kSearching;
        if (search_.joinable()) search_.join();
        search_ = std::thread([this] {
#ifdef _OPENMP
            omp_set_num_threads(std::max(1, threads_));
#endif
            result_ = calibration_->run();
            state_ = kFound;
        });
    }

    /// Uses the result of the search if it passed its own check.
    void finish(const std::string& camera, const std::string& lidar) {
        search_.join();
        calibration_.reset();
        const auto& c = result_.correction;
        if (result_.accepted) {
            if (c.isZero())
                ROS_INFO("[lidar cloud] the given calibration stays, no correction explains the map better (unexplained share %.3f)", result_.before);
            else
                ROS_INFO("[lidar cloud] calibration corrected by (%.2f %.2f %.2f) deg and (%.2f %.2f %.2f) m, unexplained share %.3f -> %.3f",
                         c[0], c[1], c[2], c[3], c[4], c[5], result_.before, result_.after);
            use(result_.camera_from_lidar, camera, lidar);
            state_ = kDone;
        } else {
            ROS_WARN("[lidar cloud] no distinct calibration (rise %.1f %%), the given one stays and new frames are collected", 100.0 * result_.rise);
            state_ = kCollecting;
        }
    }

    void use(const Eigen::Isometry3d& camera_from_lidar, const std::string& camera, const std::string& lidar) {
        camera_from_lidar_ = camera_from_lidar;
        geometry_msgs::TransformStamped msg = tf2::eigenToTransform(camera_from_lidar);
        msg.header.stamp = ros::Time::now();
        msg.header.frame_id = camera;
        msg.child_frame_id = lidar;
        calibration_pub_.publish(msg);
    }

    enum State { kCollecting, kSearching, kFound, kDone };

    tf2_ros::Buffer tf_;
    tf2_ros::TransformListener listener_;
    ros::Subscriber info_sub_;
    ros::Publisher cloud_pub_, calibration_pub_;
    message_filters::Subscriber<sensor_msgs::PointCloud2> cloud_sub_;
    message_filters::Subscriber<sensor_msgs::Image> probs_sub_, vacuity_sub_;
    std::unique_ptr<message_filters::Synchronizer<Policy>> sync_;

    std::string map_frame_;
    double min_range_ = 0.3, max_range_ = 30.0, threshold_ = 1.0;
    bool rectified_ = false;
    hesfm::CameraModel camera_;
    std::unique_ptr<Eigen::Isometry3d> given_;                  ///< calibration from tf
    Eigen::Isometry3d camera_from_lidar_ = Eigen::Isometry3d::Identity();       ///< calibration in use

    bool calibrate_ = true;
    int frames_ = 100, threads_ = 2, classes_ = 0;
    double spacing_ = 1.0;
    hesfm::SelfCalibrationConfig config_;
    std::unique_ptr<hesfm::SelfCalibration> calibration_;
    Eigen::Vector3d last_ = Eigen::Vector3d::Zero();
    std::thread search_;                                        ///< owns calibration_ and result_ while state_ is kSearching
    std::atomic<int> state_{kCollecting};
    hesfm::SelfCalibration::Result result_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "lidar_semantic_cloud_node");
    ros::NodeHandle nh, pnh("~");
    LidarSemanticCloudNode node(nh, pnh);
    ros::spin();
    return 0;
}
