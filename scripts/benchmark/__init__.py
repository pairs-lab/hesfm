"""
HESFM outdoor mapping benchmark tooling (RELLIS-3D, EBS / E2-BKI protocol).

Modules
-------
rellis_lidar      RELLIS-3D scan/label/pose/calibration loaders and the
                  LiDAR -> camera projection geometry (mirrors the official
                  RELLIS ``lidar2img`` maths, including the FOV pre-filter and
                  the inverted ``transforms.yaml`` convention).
frame_format      Reader/writer for the ``.hbf`` benchmark frame binary format
                  shared with the C++ runner (``src/tools/hesfm_benchmark.cpp``)
                  plus the ``index.json`` sidecar.
rellis_precompute CLI: 2-D evidential segmentation -> Dirichlet alpha per LiDAR
                  return -> world-frame ``.hbf`` frames.

Author: Anonymous Authors
"""

__all__ = ["rellis_lidar", "frame_format"]
