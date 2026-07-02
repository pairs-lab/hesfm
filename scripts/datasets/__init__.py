"""Outdoor semantic-segmentation datasets for HESFM EDL training."""

from .rellis_offroad import (
    RellisOffroad,
    OFFROAD7_NAMES,
    OFFROAD7_PALETTE,
    OFFROAD7_IGNORE_INDEX,
)

__all__ = [
    "RellisOffroad",
    "OFFROAD7_NAMES",
    "OFFROAD7_PALETTE",
    "OFFROAD7_IGNORE_INDEX",
]
