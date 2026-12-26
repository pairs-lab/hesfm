#!/usr/bin/env python3
"""The LiDAR cloud node on a synthetic street: scans and network images in, semantic cloud and calibration out.

    rostest hesfm lidar_cloud.test

The ground and two walls carry patches of three classes and the network recognizes them without an error. The image
is taken 40 ms after the scan, and the LiDAR turns meanwhile. The camera of the first node has a calibration in tf that
is wrong by 2 deg. A second node gets the same images with the true one and does not search.
"""
import unittest

import numpy as np
import rospy
import rostest
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf.transformations import quaternion_from_matrix, quaternion_matrix, rotation_matrix
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

WIDTH, HEIGHT, FOCAL, CLASSES, VACUITY = 240, 152, 175.0, 3, 0.2
DELAY, PERIOD, SPEED = 0.04, 0.2, 3.0
# LiDAR x forward, y left, z up. Camera x right, y down, z forward, 25 cm lower.
TRUE = np.array([[0, -1, 0, 0], [0, 0, -1, -0.25], [1, 0, 0, -0.1], [0, 0, 0, 1.0]])
ERROR = rotation_matrix(np.radians(2.0), [0.6, -0.4, 0.7])


def pose(t):
    """LiDAR in the map, t seconds after the start."""
    T = rotation_matrix(0.3 * np.sin(2.0 * t), [0, 0, 1])       # up to 1.4 deg between scan and image
    T[:3, 3] = SPEED * t, np.sin(0.8 * t), 1.5
    return T


def hit(T, rays):
    """First surface on every ray from the origin of T, the ground or a wall 6 m to the side and 4 m high."""
    d, o = rays @ T[:3, :3].T, T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
        wall = (6.0 * np.sign(d[:, 1]) - o[1]) / d[:, 1]
        wall[~(o[2] + wall * d[:, 2] < 4.0)] = np.inf
    far = np.minimum(ground, wall)
    p = np.full(d.shape, np.nan)
    p[far < 60] = o + far[far < 60, None] * d[far < 60]
    return p


def patch(p):
    i, j = np.floor(p[:, 0] / 1.7), np.floor((p[:, 1] + 2 * p[:, 2]) / 1.3)
    return ((i * 7919 + j * 104729) % CLASSES).astype(int)


def message(T, parent, child, stamp):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, parent, child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = T[:3, 3]
    q = m.transform.rotation
    q.x, q.y, q.z, q.w = quaternion_from_matrix(T)
    return m


def image(data, stamp, camera):
    data = data.astype(np.float32)
    m = Image(height=HEIGHT, width=WIDTH, encoding=f"32FC{data.shape[2]}", step=data.strides[0], data=data.tobytes())
    m.header.stamp, m.header.frame_id = stamp, camera
    return m


class TestLidarCloud(unittest.TestCase):
    def setUp(self):
        rospy.init_node("test_lidar_cloud")
        self.calibrations, self.clouds, self.true_clouds, self.random = [], [], [], np.random.default_rng(0)
        self.static, self.moving = StaticTransformBroadcaster(), TransformBroadcaster()
        self.static.sendTransform([message(np.linalg.inv(T), "lidar", name, rospy.Time.now())
                                   for name, T in (("camera", ERROR @ TRUE), ("true_camera", TRUE))])
        self.pub = [rospy.Publisher(name, kind, queue_size=5) for name, kind in (
            ("/camera_info", CameraInfo), ("/points", PointCloud2), ("/hesfm/semantic_probs", Image), ("/hesfm/semantic_uncertainty", Image),
            ("/true/semantic_probs", Image), ("/true/semantic_uncertainty", Image))]
        rospy.Subscriber("/lidar_semantic_cloud_node/calibration", TransformStamped, self.calibrations.append)
        rospy.Subscriber("/hesfm/semantic_cloud", PointCloud2, self.clouds.append)
        rospy.Subscriber("/true/semantic_cloud", PointCloud2, self.true_clouds.append)
        while any(p.get_num_connections() == 0 for p in self.pub):
            rospy.sleep(0.1)
        self.start = rospy.Time.now()

    def send(self):
        scan = rospy.Time.now()
        shot = scan + rospy.Duration(DELAY)
        t = (scan - self.start).to_sec()
        self.moving.sendTransform([message(pose(t), "map", "lidar", scan), message(pose(t + DELAY), "map", "lidar", shot)])

        info = CameraInfo(height=HEIGHT, width=WIDTH, K=[FOCAL, 0, WIDTH / 2, 0, FOCAL, HEIGHT / 2, 0, 0, 1])
        info.header.stamp, info.header.frame_id = shot, "camera"
        v, u = np.mgrid[:HEIGHT, :WIDTH]                        # whole numbers are pixel centers
        rays = np.stack([(u - WIDTH / 2) / FOCAL, (v - HEIGHT / 2) / FOCAL, np.ones_like(u)], -1).reshape(-1, 3)
        p = hit(pose(t + DELAY) @ np.linalg.inv(TRUE), rays)
        seen = np.isfinite(p[:, 0])
        belief = np.zeros((len(p), CLASSES))
        belief[np.flatnonzero(seen), patch(p[seen])] = 1 - VACUITY
        vacuity = np.where(seen, VACUITY, 1.0)

        yaw, pitch = self.random.uniform(-0.8, 0.8, 6000), self.random.uniform(-0.45, 0.05, 6000)
        x = np.linalg.inv(pose(t)) @ np.c_[hit(pose(t), np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)], 1)), np.ones(6000)].T
        x = x[:3].T.astype(np.float32)                          # rays into the sky stay in the cloud as nan
        cloud = PointCloud2(height=1, width=len(x), point_step=12, row_step=12 * len(x), data=x.tobytes(),
                            fields=[PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1) for k, n in enumerate("xyz")])
        cloud.header.stamp, cloud.header.frame_id = scan, "lidar"
        probs, vacuity = (belief + vacuity[:, None] / CLASSES).reshape(HEIGHT, WIDTH, CLASSES), vacuity.reshape(HEIGHT, WIDTH, 1)
        for pub, msg in zip(self.pub, (info, cloud, *(image(x, shot, name) for name in ("camera", "true_camera") for x in (probs, vacuity)))):
            pub.publish(msg)

    def right(self, msg):
        """Share of the points with the class of their place on the street."""
        names = [f.name for f in msg.fields]
        self.assertEqual(names, ["x", "y", "z", "rgb", "label", "confidence", "uncertainty", "probs"])
        self.assertEqual((msg.fields[-1].count, msg.header.frame_id), (CLASSES, "lidar"))
        c = np.frombuffer(msg.data, dtype=[(n, "<u4" if n in ("rgb", "label") else "<f4") for n in names[:-1]] + [("probs", "<f4", (CLASSES,))])
        self.assertGreater(len(c), 1000)
        self.assertTrue(np.allclose(c["probs"].sum(1), 1, atol=1e-4))
        c = c[c["uncertainty"] < 0.5]                           # the others lie at the border to the sky
        p = pose((msg.header.stamp - self.start).to_sec()) @ np.stack([c["x"], c["y"], c["z"], np.ones(len(c))])
        return (patch(p[:3].T) == c["label"]).mean()

    def error(self, k):
        """Angle in deg between a published calibration and the true one."""
        t = self.calibrations[k].transform
        R = quaternion_matrix([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])[:3, :3] @ TRUE[:3, :3].T
        return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

    def test_street(self):
        rate, end = rospy.Rate(1 / PERIOD), rospy.Time.now() + rospy.Duration(60)
        while len(self.calibrations) < 2 and rospy.Time.now() < end:
            self.send()
            rate.sleep()
        self.assertEqual(len(self.calibrations), 2, "no calibration was found")
        self.assertAlmostEqual(self.error(0), 2.0, delta=0.05)
        self.assertLess(self.error(1), 1.0)                     # 0.1 to 0.5 deg in 24 simulated drives
        before = np.mean([self.right(m) for m in self.clouds[:10]])
        self.clouds.clear()
        for _ in range(5):
            self.send()
            rate.sleep()
        self.assertTrue(self.clouds, "the cloud stopped after the calibration")
        after = np.mean([self.right(m) for m in self.clouds[-3:]])
        self.assertGreater(after, before + 0.05)
        self.assertGreater(len(self.true_clouds), 10)           # exact pixels and the motion until the image
        self.assertGreater(np.mean([self.right(m) for m in self.true_clouds]), 0.92)


if __name__ == "__main__":
    rostest.rosrun("hesfm", "test_lidar_cloud", TestLidarCloud)
