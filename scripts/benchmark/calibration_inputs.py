#!/usr/bin/env python3
"""
Inputs of hesfm_calibrate for a recorded sequence of RELLIS-3D or KITTI-360.

    calibration_inputs.py rellis   --seq 00004 --checkpoint <last.pth> --out <stem>
    calibration_inputs.py kitti360 --seq 0010  --checkpoint <best.pth> --out <stem>
    rosrun hesfm hesfm_calibrate <stem>.bin <stem>.npy --json correction.json
    rellis_precompute.py ... --correction correction.json

Writes <stem>.bin (camera, given calibration, LiDAR points in the LiDAR frame and in the map frame) and
<stem>.npy (belief of the network at a quarter of the image size, float16). No annotation is read. The points of
KITTI-360 are moved to the time of the image first, because its scans are stored as measured.

Author: Anonymous Authors
"""
import argparse
import json
import os
import sys

import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import kitti360_lidar as kl  # noqa: E402
from benchmark import rellis_lidar as rl  # noqa: E402
from benchmark import rellis_precompute as rp  # noqa: E402

BLOCK = 4       # pixels of the image per value of the belief, in each direction


def load_correction(path: str) -> np.ndarray:
    """4x4 correction in the camera frame from the JSON file of hesfm_calibrate, new calibration = correction @ old."""
    from scipy.spatial.transform import Rotation
    with open(path) as f:
        result = json.load(f)
    if not result["accepted"]:
        raise ValueError(f"{path}: the search was rejected by its own check")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(result["correction"][:3])).as_matrix()
    T[:3, 3] = result["correction"][3:]
    return T


def rellis_source(args):
    """Camera, calibration and a function that gives image, LiDAR points and map points of a frame."""
    seq_dir = rp.resolve_seq_dir(args.data_root or rp.DEFAULT_DATA_ROOT, args.seq)
    calib = rl.load_sequence_calib(seq_dir, "os1", release=args.release)
    images = {f.index: f.image for f in rl.list_image_frames(seq_dir, annotated_only=not args.all_frames)}
    frames = [i for i in sorted(images) if i < calib.num_poses and os.path.isfile(rl.scan_paths(seq_dir, "os1", i)[0])]

    def frame(i):
        x = rl.load_scan(rl.scan_paths(seq_dir, "os1", i)[0])[:, :3].astype(np.float64)
        return images[i], calib.at_image_time(x, i), rl.transform_points(calib.T_lidar_world(i, 0), x)

    return calib.K, calib.dist, calib.T_lidar_cam, (calib.img_w, calib.img_h), frames, frame


def kitti360_source(args):
    root = os.path.expanduser(args.data_root or kl.DEFAULT_DATA_ROOT)
    calib = kl.load_sequence_calib(root, args.seq)
    frames = kl.list_frames(root, args.seq, calib, annotated_only=not args.all_frames)

    def frame(i):
        x = kl.load_scan(kl.scan_path(root, args.seq, i))[:, :3].astype(np.float64)
        x = kl.compensate_motion(calib, x, i)
        return kl.image_path(root, args.seq, i), x, kl.transform_points(calib.T_velo_bench(i, frames[0]), x)

    return calib.K, np.zeros(5), calib.T_velo_rect, (calib.img_w, calib.img_h), frames, frame


def in_view(x, K, T, size, min_range):
    """Points that some calibration within the search limits can put into the image."""
    y = x @ T[:3, :3].T + T[:3, 3]
    z = np.maximum(y[:, 2], 1e-6)
    return ((np.linalg.norm(x, axis=1) > min_range) & (y[:, 2] > 0.5) & (np.abs(y[:, 0] / z) < 1.3 * size[0] / 2 / K[0, 0])
            & (np.abs(y[:, 1] / z) < 1.4 * size[1] / 2 / K[1, 1]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=("rellis", "kitti360"))
    p.add_argument("--seq", required=True)
    p.add_argument("--checkpoint", required=True, help="evidential checkpoint")
    p.add_argument("--out", required=True, help="stem of the two output files")
    p.add_argument("--data-root", default=None)
    p.add_argument("--release", default=None, help="RELLIS-3D files of December 2026, see rellis_precompute.py")
    p.add_argument("--all-frames", action="store_true", help="also use frames without an annotation")
    p.add_argument("--first", type=int, default=0, help="index of the first frame")
    p.add_argument("--every", type=int, default=5, help="use one frame in n")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--min-range", type=float, default=1.0, help="nearest point in m")
    p.add_argument("--scale", type=float, default=None, help="image scale of the network, default 0.5 for rellis and 1 for kitti360")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    import torch
    K, lens, T, size, frames, frame = (rellis_source if args.dataset == "rellis" else kitti360_source)(args)
    frames = [i for i in frames if i >= args.first][::args.every][:args.max_frames]
    if not frames:
        print("no frames selected", file=sys.stderr)
        return 2
    network = rp.EvidentialSegmenter(args.checkpoint, args.device, scale=args.scale or (0.5 if args.dataset == "rellis" else 1.0))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows, cols, classes = size[1] // BLOCK, size[0] // BLOCK, network.num_classes
    beliefs = np.lib.format.open_memmap(args.out + ".npy", "w+", np.float16, (len(frames), classes, rows, cols))
    lidar, world, index = [], [], []
    for n, i in enumerate(frames):
        path, x, w = frame(i)
        alpha = network.infer(rp.load_image_rgb(path))
        belief = (alpha - 1) / alpha.sum(0, keepdim=True)
        beliefs[n] = torch.nn.functional.avg_pool2d(belief[None].float(), BLOCK)[0].cpu().numpy()
        keep = in_view(x, K, T, size, args.min_range)
        lidar.append(x[keep].astype(np.float32))
        world.append(w[keep].astype(np.float32))
        index.append(np.full(int(keep.sum()), n, np.int32))
    beliefs.flush()
    lidar, world, index = (np.concatenate(a) for a in (lidar, world, index))
    with open(args.out + ".bin", "wb") as f:
        f.write(np.array([len(lidar), len(frames), classes, rows, cols, *size, 0], np.int64).tobytes())
        f.write(np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *np.ravel(lens)[:4]], np.float64).tobytes())
        f.write(np.asarray(T, np.float64).tobytes())
        for a in (lidar, world, index):
            f.write(a.tobytes())
    print(f"{args.out}: {len(frames)} frames from {frames[0]} to {frames[-1]}, {len(lidar)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
