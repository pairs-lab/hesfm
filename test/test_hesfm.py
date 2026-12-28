#!/usr/bin/env python3
"""The two mapping nodes on a synthetic room: images in, evidential map and costs out.

    rostest hesfm mapping_nodes.test [nodelets:=true | evidential:=true]

The camera stands 1 m above the floor and looks at a wall 2.5 m ahead. The network is sure about every
pixel except the floor on the left, where it reports an uncertainty of 0.9. With evidential:=true it also
gives the probability of every class, and on the left it believes in the floor with 0.4 and in a chair with 0.2.
"""
import sys
import unittest

import numpy as np
import rospy
import rostest
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_srvs.srv import Empty
from tf2_ros import StaticTransformBroadcaster

WIDTH, HEIGHT, FOCAL, AHEAD = 320, 240, 150.0, 2.5
WALL, FLOOR, CHAIR, CLASSES = 0, 1, 3, 13 # compact classes of config/hesfm_params.yaml
SURE, UNSURE, HALF = 0.1, 0.9, 0.4


def room():
    """Depth [mm], label image, and where the network is unsure."""
    x, y = np.meshgrid((np.arange(WIDTH) - WIDTH / 2) / FOCAL, (np.arange(HEIGHT) - HEIGHT / 2) / FOCAL)
    floor = 1.0 / np.maximum(y, 1e-6)
    depth = np.minimum(floor, AHEAD)
    label = np.where(floor < AHEAD, FLOOR, WALL)
    unsure = (label == FLOOR) & (x * depth < -0.4)
    return (1000 * depth).astype(np.uint16), label.astype(np.uint8), unsure


def opinion(label, unsure):
    """Vacuity and class probabilities, p = belief + vacuity / classes."""
    belief = np.zeros((HEIGHT, WIDTH, CLASSES), np.float32)
    np.put_along_axis(belief, label[..., None].astype(int), np.where(unsure, 0.4, 1 - SURE)[..., None], 2)
    belief[unsure, CHAIR] = 0.2
    vacuity = np.where(unsure, HALF, SURE).astype(np.float32)
    return vacuity, belief + vacuity[..., None] / CLASSES


def image(data, encoding, stamp):
    msg = Image(height=HEIGHT, width=WIDTH, encoding=encoding, step=data.strides[0], data=data.tobytes())
    msg.header.stamp, msg.header.frame_id = stamp, "camera"
    return msg


class TestMappingNodes(unittest.TestCase):
    def setUp(self):
        rospy.init_node("test_hesfm")
        pose = TransformStamped()
        pose.header.frame_id, pose.child_frame_id, pose.header.stamp = "map", "camera", rospy.Time.now()
        pose.transform.translation.z = 1.0
        q = pose.transform.rotation      # optical axes (right, down, forward) in a map with x forward, z up
        q.x, q.y, q.z, q.w = -0.5, 0.5, -0.5, 0.5
        self.tf = StaticTransformBroadcaster()
        self.tf.sendTransform(pose)
        self.maps = []
        rospy.Subscriber("evidential_map", PointCloud2, self.maps.append)
        self.evidential = rospy.get_param("~evidential", False)
        topics = (["/camera/color/camera_info", "/camera/aligned_depth_to_color/image_raw", "/hesfm/semantic_image",
                   "/hesfm/semantic_uncertainty", "/hesfm/semantic_probs"] if self.evidential else
                  ["depth/camera_info", "depth/image_rect_raw", "semantic/image", "semantic/uncertainty"])
        self.pub = [rospy.Publisher(name, Image if k else CameraInfo, queue_size=1) for k, name in enumerate(topics)]

    def send(self, blind=False):
        """One set of images, with an empty depth image if the camera is blind."""
        now = rospy.Time.now()
        info = CameraInfo(height=HEIGHT, width=WIDTH, K=[FOCAL, 0, WIDTH / 2, 0, FOCAL, HEIGHT / 2, 0, 0, 1])
        info.header.stamp, info.header.frame_id = now, "camera"
        depth, label, unsure = room()
        images = [image(0 * depth if blind else depth, "16UC1", now), image(label, "mono8", now)]
        if self.evidential:
            vacuity, probs = opinion(label, unsure)
            images += [image(vacuity, "32FC1", now), image(probs, f"32FC{CLASSES}", now)]
        else:
            images.append(image((255 * np.where(unsure, UNSURE, SURE)).astype(np.uint8), "mono8", now))
        for pub, msg in zip(self.pub, [info] + images):
            pub.publish(msg)

    def cells(self):
        end = rospy.Time.now() + rospy.Duration(30)
        while any(pub.get_num_connections() == 0 for pub in self.pub) and rospy.Time.now() < end:
            rospy.sleep(0.1)
        for _ in range(3):              # frames without a single depth reading must not stop the nodes
            self.send(blind=True)
            rospy.sleep(0.2)
        self.assertFalse(self.maps)
        def views():
            msg = self.maps[-1]
            return np.median(np.frombuffer(msg.data, "<f4").reshape(-1, msg.point_step // 4)[:, 8])
        while rospy.Time.now() < end and not (self.maps and views() >= 4):
            self.send()
            rospy.sleep(0.5)
        self.assertTrue(self.maps, "the mapper published no map")
        self.assertGreaterEqual(views(), 4)
        msg = self.maps[-1]
        self.assertEqual(msg.header.frame_id, "map")
        names = [f.name for f in msg.fields]
        self.assertEqual(names, ["x", "y", "z", "label", "confidence", "vacuity", "conflict", "nav_cost", "num_obs",
                                 "conflict_point", "conflict_space", "conflict_time"])
        return np.frombuffer(msg.data, dtype=[(n, "<u4" if n == "label" else "<f4") for n in names])

    def test_room(self):
        c = self.cells()
        self.assertGreater(len(c), 1000)
        floor = (np.abs(c["z"]) < 0.03) & (c["x"] < AHEAD - 0.2)
        wall = (np.abs(c["x"] - AHEAD) < 0.03) & (c["z"] > 0.3)
        sure, unsure = floor & (c["y"] < 0.2), floor & (c["y"] > 0.6)
        self.assertGreater(min(sure.sum(), unsure.sum(), wall.sum()), 100)

        self.assertGreater((c["label"][floor] == FLOOR).mean(), 0.99)
        self.assertGreater((c["label"][wall] == WALL).mean(), 0.99)
        # The doubt of the network arrives in the map, and with it the belief in the other classes. The n frames
        # that a cell has seen count as n / (1 + 0.4 (n - 1)) independent views (map/view_correlation).
        views = c["num_obs"] / (1 + 0.4 * (c["num_obs"] - 1))
        for place, u, other in ((sure, SURE, 0.0), (unsure, HALF, 0.2) if self.evidential else (unsure, UNSURE, 0.0)):
            whole = views[place] * (1 - u) + u
            self.assertAlmostEqual(np.median(c["vacuity"][place] - u / whole), 0, delta=0.05)
            self.assertAlmostEqual(np.median(c["conflict"][place] - views[place] * other / whole), 0, delta=0.05)
        # Every pixel on the left believes in two classes, so the conflict lies inside the points.
        parts = [c["conflict_" + k] for k in ("point", "space", "time")]
        self.assertLess(np.abs(sum(parts) - c["conflict"]).max(), 1e-4)
        self.assertGreater(np.median(parts[0][unsure] - 0.9 * c["conflict"][unsure]), -1e-6)
        # A sure floor is cheap and a wall is expensive. A doubtful floor costs what speaks against it, because
        # the other level surfaces of the room are floor as well (map/base_rate shape).
        cost = [np.median(c["nav_cost"][k]) for k in (sure, unsure, wall)]
        self.assertLess(cost[0], 20)
        self.assertGreater(cost[2], 80)
        self.assertAlmostEqual(cost[1], np.median(100 * c["conflict"][unsure]), delta=10)

        rospy.wait_for_service("reset_map", timeout=5)
        rospy.ServiceProxy("reset_map", Empty)()
        rospy.sleep(1.0)
        self.maps.clear()
        rospy.sleep(2.0)
        self.assertFalse(self.maps, "the map was not empty after the reset")


if __name__ == "__main__":
    rostest.rosrun("hesfm", "test_hesfm", TestMappingNodes, sys.argv)
