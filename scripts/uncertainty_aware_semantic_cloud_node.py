#!/usr/bin/env python3
"""
Lifts the output of an evidential network to a semantic cloud for the mapper.

Subscribes (synchronized)
    ~depth_topic                 registered depth, 16UC1 in mm or 32FC1 in m
    ~camera_info_topic           intrinsics of the depth image
    /hesfm/semantic_image        label of every pixel
    /hesfm/semantic_uncertainty  vacuity of every pixel
    /hesfm/semantic_probs        class probabilities of every pixel (32FC<C>)
Publishes
    /hesfm/semantic_cloud        x, y, z, rgb, label, confidence, uncertainty and probs of every point

Every point keeps its doubt and enters the map. ~uncertainty_threshold below 1 leaves out points whose vacuity
is higher.
"""
import message_filters
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

TYPES = {"<f4": PointField.FLOAT32, "<u4": PointField.UINT32}


def semantic_cloud(depth, label, vacuity, probs, K, near, far, step=1, threshold=1.0):
    """Structured array with one row per pixel of a valid depth. depth is in meters."""
    v, u = (a.ravel() for a in np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step])
    z = depth[v, u]
    keep = np.isfinite(z) & (z > near) & (z < far) & (vacuity[v, u] <= threshold)
    v, u, z = v[keep], u[keep], z[keep]
    p = probs[v, u].reshape(len(z), probs[0, 0].size)
    out = np.zeros(len(z), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4"), ("label", "<u4"),
                                  ("confidence", "<f4"), ("uncertainty", "<f4"), ("probs", "<f4", (p.shape[1],))])
    out["x"], out["y"], out["z"] = (u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z
    out["label"] = label[v, u]
    out["rgb"] = (out["label"].astype(np.uint64) * 2654435761) & 0xFFFFFF           # a color per class
    out["confidence"], out["uncertainty"], out["probs"] = p.max(1) if len(p) else 0, vacuity[v, u], p
    return out


def to_message(points, header):
    fields = []
    for name in points.dtype.names:
        kind, offset = points.dtype.fields[name][:2]
        fields.append(PointField(name=name, offset=offset, datatype=TYPES[kind.base.str], count=int(np.prod(kind.shape, dtype=int))))
    size = points.dtype.itemsize
    return PointCloud2(header=header, height=1, width=len(points), fields=fields, is_bigendian=False, point_step=size,
                       row_step=size * len(points), is_dense=True, data=points.tobytes())


class SemanticCloudNode:
    def __init__(self):
        self.near, self.far = rospy.get_param("~depth_min_m", 0.3), rospy.get_param("~depth_max_m", 6.0)
        self.step, self.threshold = rospy.get_param("~subsample", 2), rospy.get_param("~uncertainty_threshold", 1.0)
        self.bridge, self.K = CvBridge(), None
        self.pub = rospy.Publisher("/hesfm/semantic_cloud", PointCloud2, queue_size=2)
        rospy.Subscriber(rospy.get_param("~camera_info_topic", "/camera/color/camera_info"), CameraInfo, self.on_info, queue_size=1)
        images = [message_filters.Subscriber(topic, Image) for topic in (
            rospy.get_param("~depth_topic", "/camera/aligned_depth_to_color/image_raw"),
            "/hesfm/semantic_image", "/hesfm/semantic_uncertainty", "/hesfm/semantic_probs")]
        self.sync = message_filters.ApproximateTimeSynchronizer(images, rospy.get_param("~queue_size", 5), rospy.get_param("~approx_sync_slop", 0.05))
        self.sync.registerCallback(self.on_images)

    def on_info(self, msg):
        self.K = np.array(msg.K, dtype=np.float64).reshape(3, 3)

    def on_images(self, *images):
        if self.K is None:
            rospy.logwarn_throttle(5.0, "waiting for the camera intrinsics")
            return
        try:
            self.lift(*images)
        except Exception as error:      # the synchronizer keeps its lock when a callback raises, and stops for good
            rospy.logerr_throttle(5.0, f"frame left out, {error}")

    def lift(self, depth_msg, label, vacuity, probs):
        depth, label, vacuity, probs = (self.bridge.imgmsg_to_cv2(m) for m in (depth_msg, label, vacuity, probs))
        depth = depth.astype(np.float32) * (0.001 if depth.dtype == np.uint16 else 1.0)
        points = semantic_cloud(depth, label, vacuity, probs, self.K, self.near, self.far, self.step, self.threshold)
        self.pub.publish(to_message(points, depth_msg.header))


if __name__ == "__main__":
    rospy.init_node("uncertainty_aware_semantic_cloud_node")
    SemanticCloudNode()
    rospy.spin()
