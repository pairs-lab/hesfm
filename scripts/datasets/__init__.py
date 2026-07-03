"""Outdoor + indoor semantic-segmentation datasets for HESFM EDL training."""

from .rellis_offroad import (
    RellisOffroad,
    OFFROAD7_NAMES,
    OFFROAD7_PALETTE,
    OFFROAD7_IGNORE_INDEX,
)
from .rugd_offroad import RugdOffroad, RUGD_SPLITS
from .sunrgbd_indoor import (
    SunRgbdIndoor,
    SUNRGBD37_NAMES,
    SUNRGBD37_IGNORE_INDEX,
)

__all__ = [
    "RellisOffroad",
    "RugdOffroad",
    "RUGD_SPLITS",
    "SunRgbdIndoor",
    "OFFROAD7_NAMES",
    "OFFROAD7_PALETTE",
    "OFFROAD7_IGNORE_INDEX",
    "SUNRGBD37_NAMES",
    "SUNRGBD37_IGNORE_INDEX",
]
