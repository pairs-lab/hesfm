#!/usr/bin/env python3
"""
ROS Noetic node: SegFormer (MiT-B0..B5) + EDL evidential semantic segmentation,
RGB-only.

The outdoor front-end of HESFM. Loads a checkpoint written by
scripts/training/train_segformer_evidential.py (RELLIS-3D / RUGD 7-class or
SUN RGB-D 37-class) and turns every RGB frame into a per-pixel Dirichlet.
No depth is consumed -- the correct modality for RELLIS-3D / RUGD / KITTI-360
(RGB + LiDAR, no dense aligned depth).

Subscribes to:
    ~rgb_topic  (sensor_msgs/Image)  rgb8 | bgr8 | rgba8 | bgra8 | mono8 are
                                     handled explicitly; anything else goes
                                     through cv_bridge's rgb8 conversion.

Publishes (same topics / encodings as esanet_ and dformerv2_evidential_node,
so the cloud builder and mapper are model-agnostic):
    /hesfm/semantic_image          mono8     argmax label
    /hesfm/semantic_color          bgr8      palette visualisation (ckpt_io.palette_for)
    /hesfm/semantic_probs          32FC<C>   predictive mean mu = alpha / S
    /hesfm/semantic_uncertainty    32FC1     vacuity u = C / S   (F-EDL: C / (S + tau))
    /hesfm/semantic_alpha          32FC<C>   Dirichlet alpha (optional; large)
Every output carries the input image's header (stamp + frame_id) and its
resolution.

Parameters (private):
    ~checkpoint        str    required
    ~device            str    cuda:0
    ~fp16              bool   false   torch.autocast(float16) forward
    ~inference_scale   float  0.5     network input = frame x scale; outputs are
                                      bilinearly upsampled to the frame size
                                      (training used ds_factor 2 on 1920x1200)
    ~interp            str    area    downscale filter: area | linear | pil
    ~publish_probs     bool   true
    ~publish_alpha     bool   false
    ~publish_color     bool   true
    ~publish_uncertainty bool true
    ~queue_size        int    2
    ~process_every_n   int    1       keep one frame in n (drop the rest)
    ~num_classes       int    -       optional; must equal the checkpoint's or
                                      the node exits (fatal)
    ~hf_offline        bool   false   export HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE
                                      before importing transformers
    ~warmup            bool   true    one dummy forward at start-up

Hub access: the MiT-B0..B5 configs are built from a local table
(evidential/ckpt_io.segformer_config_for), so the shipped checkpoints load
with no network and no HuggingFace cache. Only an unknown `backbone` id in a
checkpoint falls back to SegformerConfig.from_pretrained, which needs the hub
(or its cache) the first time; ~hf_offline:=true forbids any network access.

Preprocessing/inference is shared with scripts/tools/eval_segformer_offline.py
through evidential/segformer_infer.py: run that evaluator on a checkpoint to
certify what this node will publish.

The per-class float images are assembled by hand (not cv_bridge.cv2_to_imgmsg,
which cannot encode 32FC<n> for n > 4 on Noetic); cv_bridge.imgmsg_to_cv2
with 'passthrough' decodes them fine on the subscriber side.

Upsampling note: mu, u and alpha are each bilinearly upsampled from the
network's H/4 x W/4 grid to the frame size, as the trainer's evaluate() did
(the certified mIoU/ECE are measured on the upsampled mu). At the frame
resolution mu therefore equals alpha/S only up to interpolation (mean
|delta| ~1e-3, argmax agreement 99.8 %, exact at the native grid); consumers
that need a self-consistent Dirichlet should recompute mu/u from
/hesfm/semantic_alpha (~publish_alpha:=true).
"""

from __future__ import annotations

import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from std_msgs.msg import Header

_TAG = "[segformer_evidential_node]"


def _imgmsg(arr: np.ndarray, encoding: str, header: Header) -> Image:
    """sensor_msgs/Image from an HxW or HxWxC array (any channel count)."""
    arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(arr.strides[0])
    msg.data = arr.tobytes()
    return msg


class SegFormerEvidentialNode:

    def __init__(self) -> None:
        rospy.init_node("segformer_evidential_node")

        if rospy.get_param("~hf_offline", False):
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        checkpoint = rospy.get_param("~checkpoint", "")
        if not checkpoint:
            rospy.logfatal(f"{_TAG} ~checkpoint is required")
            sys.exit(1)
        checkpoint = os.path.expanduser(checkpoint)
        if not os.path.isfile(checkpoint):
            rospy.logfatal(f"{_TAG} checkpoint not found: {checkpoint}")
            sys.exit(1)

        device = rospy.get_param("~device", "cuda:0")
        fp16 = bool(rospy.get_param("~fp16", False))
        scale = float(rospy.get_param("~inference_scale", 0.5))
        interp = str(rospy.get_param("~interp", "area"))
        self.publish_probs = bool(rospy.get_param("~publish_probs", True))
        self.publish_alpha = bool(rospy.get_param("~publish_alpha", False))
        self.publish_color = bool(rospy.get_param("~publish_color", True))
        self.publish_unc = bool(rospy.get_param("~publish_uncertainty", True))
        self.queue_size = int(rospy.get_param("~queue_size", 2))
        self.process_every_n = max(1, int(rospy.get_param("~process_every_n", 1)))
        requested_classes = rospy.get_param("~num_classes", None)
        rgb_topic = rospy.get_param("~rgb_topic", "/camera/color/image_raw")

        # Import torch/transformers only now so ~hf_offline is honoured.
        from evidential.segformer_infer import SegFormerInfer
        t0 = time.time()
        try:
            self.infer = SegFormerInfer(checkpoint, device=device, fp16=fp16,
                                        scale=scale, interp=interp,
                                        local_only=bool(rospy.get_param("~hf_offline", False)))
        except Exception as e:  # noqa: BLE001
            rospy.logfatal(f"{_TAG} failed to load {checkpoint}: {e}")
            sys.exit(1)
        self.num_classes = self.infer.num_classes
        if requested_classes is not None and int(requested_classes) != self.num_classes:
            rospy.logfatal(f"{_TAG} ~num_classes={int(requested_classes)} but the checkpoint "
                           f"has {self.num_classes} classes ({self.infer.ck.get('dataset')}); "
                           f"fix the launch/config so the whole pipeline agrees")
            sys.exit(1)
        # Expose the resolved class set for downstream nodes / introspection.
        rospy.set_param("~num_classes", self.num_classes)
        rospy.set_param("~class_names", self.infer.class_names)
        rospy.loginfo(f"{_TAG} loaded in {time.time() - t0:.1f}s: {self.infer.summary}")
        rospy.loginfo(f"{_TAG} device={self.infer.device} fp16={self.infer.fp16} "
                      f"inference_scale={self.infer.scale} interp={self.infer.interp} "
                      f"process_every_n={self.process_every_n}")
        if str(self.infer.ck.get("normalization", "imagenet_rgb")) != "imagenet_rgb":
            rospy.logwarn(f"{_TAG} checkpoint normalization is "
                          f"{self.infer.ck.get('normalization')!r}; this node applies "
                          f"ImageNet-RGB normalisation")

        if rospy.get_param("~warmup", True):
            try:
                self.infer.warmup()
            except Exception as e:  # noqa: BLE001
                rospy.logwarn(f"{_TAG} warm-up forward failed: {e}")

        self.bridge = CvBridge()
        self._warned_encodings = set()
        self._seq = 0
        self._frames = 0
        self._t_last = time.time()

        self.pub_label = rospy.Publisher("/hesfm/semantic_image", Image, queue_size=2)
        self.pub_color = rospy.Publisher("/hesfm/semantic_color", Image,
                                         queue_size=2) if self.publish_color else None
        self.pub_unc = rospy.Publisher("/hesfm/semantic_uncertainty", Image,
                                       queue_size=2) if self.publish_unc else None
        self.pub_probs = rospy.Publisher("/hesfm/semantic_probs", Image,
                                         queue_size=2) if self.publish_probs else None
        self.pub_alpha = rospy.Publisher("/hesfm/semantic_alpha", Image,
                                         queue_size=2) if self.publish_alpha else None

        self.sub = rospy.Subscriber(rgb_topic, Image, self._cb,
                                    queue_size=self.queue_size, buff_size=2 ** 26)
        rospy.loginfo(f"{_TAG} ready (C={self.num_classes}, rgb_topic={rgb_topic})")

    # ------------------------------------------------------------------
    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned_encodings:
            self._warned_encodings.add(key)
            rospy.logwarn(f"{_TAG} {text}")

    def _to_rgb(self, msg: Image):
        """Decode any colour encoding to HxWx3 uint8 RGB (None on failure)."""
        import cv2
        enc = (msg.encoding or "").lower()
        try:
            if enc in ("rgb8", "bgr8", "rgba8", "bgra8", "mono8", "8uc1", "8uc3", "8uc4"):
                cv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                if enc == "rgb8":
                    return cv
                if enc == "bgr8":
                    return cv2.cvtColor(cv, cv2.COLOR_BGR2RGB)
                if enc == "rgba8":
                    return cv2.cvtColor(cv, cv2.COLOR_RGBA2RGB)
                if enc == "bgra8":
                    return cv2.cvtColor(cv, cv2.COLOR_BGRA2RGB)
                if enc in ("mono8", "8uc1"):
                    self._warn_once(enc, f"input is {msg.encoding}: replicating the grey "
                                         f"channel to RGB (model was trained on colour)")
                    return cv2.cvtColor(cv, cv2.COLOR_GRAY2RGB)
                if enc == "8uc3":
                    self._warn_once(enc, "input is 8UC3 (no colour order): assuming BGR")
                    return cv2.cvtColor(cv, cv2.COLOR_BGR2RGB)
                self._warn_once(enc, "input is 8UC4 (no colour order): assuming BGRA")
                return cv2.cvtColor(cv, cv2.COLOR_BGRA2RGB)
            self._warn_once(enc, f"input encoding {msg.encoding!r}: converting through "
                                 f"cv_bridge to rgb8")
            cv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            if cv.dtype != np.uint8:
                self._warn_once(enc + ":dtype", f"input dtype {cv.dtype}: rescaling to uint8")
                cv = np.clip(cv.astype(np.float32) * (255.0 / max(cv.max(), 1)), 0, 255).astype(np.uint8)
            return cv
        except (CvBridgeError, cv2.error, ValueError) as e:
            rospy.logwarn_throttle(5.0, f"{_TAG} cannot decode {msg.encoding!r}: {e}")
            return None

    # ------------------------------------------------------------------
    def _cb(self, msg: Image) -> None:
        self._seq += 1
        if (self._seq - 1) % self.process_every_n != 0:
            return
        rgb = self._to_rgb(msg)
        if rgb is None:
            return

        t0 = time.time()
        try:
            out = self.infer.infer(rgb, want_alpha=self.pub_alpha is not None)
        except Exception as e:  # noqa: BLE001
            rospy.logerr_throttle(5.0, f"{_TAG} inference failed on "
                                       f"{rgb.shape[1]}x{rgb.shape[0]} {msg.encoding}: {e}")
            return
        dt = time.time() - t0

        h = Header(stamp=msg.header.stamp, frame_id=msg.header.frame_id)
        self.pub_label.publish(_imgmsg(out["label"], "mono8", h))
        if self.pub_unc is not None:
            self.pub_unc.publish(_imgmsg(out["unc"].astype(np.float32, copy=False), "32FC1", h))
        if self.pub_color is not None:
            bgr = self.infer.colorize(out["label"])[..., ::-1]
            self.pub_color.publish(_imgmsg(bgr, "bgr8", h))
        if self.pub_probs is not None:
            prob = np.transpose(out["mu"], (1, 2, 0)).astype(np.float32, copy=False)
            self.pub_probs.publish(_imgmsg(prob, f"32FC{prob.shape[2]}", h))
        if self.pub_alpha is not None and out["alpha"] is not None:
            alpha = np.transpose(out["alpha"], (1, 2, 0)).astype(np.float32, copy=False)
            self.pub_alpha.publish(_imgmsg(alpha, f"32FC{alpha.shape[2]}", h))

        self._frames += 1
        now = time.time()
        if now - self._t_last > 5.0:
            fps = self._frames / (now - self._t_last)
            rospy.loginfo(f"{_TAG} {fps:5.1f} fps (latest forward {dt * 1000:.1f} ms, "
                          f"in {rgb.shape[1]}x{rgb.shape[0]} -> net "
                          f"{out['scaled_hw'][1]}x{out['scaled_hw'][0]}, "
                          f"u_mean={float(out['unc'].mean()):.3f})")
            self._frames = 0
            self._t_last = now


def main() -> None:
    SegFormerEvidentialNode()
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
