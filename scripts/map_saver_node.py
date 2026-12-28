#!/usr/bin/env python3
"""
Map Saver Node for HESFM

Provides services for saving and loading semantic maps in various formats.

Services:
    - save_map (hesfm/SaveMap): Save map to file
    - load_map (hesfm/LoadMap): Load map from file

Supported formats:
    - PCD: Point Cloud Data (semantic labels as field)
    - PLY: Polygon File Format
    - YAML: Metadata + binary data
    - NPZ: NumPy compressed archive

Input layouts (both accepted, fields detected per message):
    - evidential_map: x,y,z,label,confidence,vacuity,conflict,nav_cost and the
                      parts conflict_point, conflict_space, conflict_time
    - semantic_map:   x,y,z,rgb
Whichever evidential fields are present are carried through to the NPZ and PCD
outputs; absent ones are simply omitted rather than saved as fabricated
defaults, so a reader can tell "not measured" from "measured as zero".

Author: Anonymous Authors
Date: 2026
"""

import rospy
import numpy as np
import struct
import math
import os
import yaml
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
import threading

from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger, TriggerResponse
from geometry_msgs.msg import Pose

import sensor_msgs.point_cloud2 as pc2


# Optional per-point evidential channels, in output order. Each entry is
# (attribute name, PCD field name, PCD type letter, numpy dtype).
EVIDENTIAL_CHANNELS = (
    ('vacuity',  'vacuity',  'F', np.float32),
    ('conflict', 'conflict', 'F', np.float32),
    ('nav_cost', 'nav_cost', 'F', np.float32),
    ('conflict_point', 'conflict_point', 'F', np.float32),
    ('conflict_space', 'conflict_space', 'F', np.float32),
    ('conflict_time',  'conflict_time',  'F', np.float32),
)


@dataclass
class MapPoint:
    """Single map point with semantic information.

    ``label``/``confidence`` fall back to defaults when the cloud does not
    carry them; the evidential channels stay ``None`` so the writers can tell
    "field absent" from "field present and zero".
    """
    x: float
    y: float
    z: float
    label: int
    confidence: float
    r: int = 128
    g: int = 128
    b: int = 128
    vacuity: Optional[float] = None
    conflict: Optional[float] = None
    nav_cost: Optional[float] = None
    conflict_point: Optional[float] = None
    conflict_space: Optional[float] = None
    conflict_time: Optional[float] = None


class MapSaverNode:
    """Map saving and loading utilities"""
    
    def __init__(self):
        rospy.init_node('map_saver_node', anonymous=False)
        
        # Parameters
        self.output_dir = rospy.get_param('~output_dir', '/tmp/hesfm_maps')
        self.auto_save = rospy.get_param('~auto_save', False)
        self.auto_save_interval = rospy.get_param('~auto_save_interval', 60.0)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # State
        self.latest_map = None
        self.map_header = None
        self.lock = threading.Lock()
        
        # Setup ROS
        self._setup_subscribers()
        self._setup_services()
        
        if self.auto_save:
            self._setup_auto_save()
        
        rospy.loginfo("Map Saver Node initialized")
        rospy.loginfo(f"  Output dir: {self.output_dir}")
    
    def _setup_subscribers(self):
        """Setup subscribers.

        Defaults to the mapper's ``evidential_map`` so vacuity/conflict/nav_cost
        are saved; remap to ``semantic_map`` for the x,y,z,rgb cloud, which the
        parser also handles.
        """
        self.input_topic = rospy.get_param('~input_topic', 'evidential_map')
        self.map_sub = rospy.Subscriber(
            self.input_topic, PointCloud2, self._map_callback, queue_size=1)
        rospy.loginfo("Subscribed to: %s", self.map_sub.resolved_name)
    
    def _setup_services(self):
        """Setup services"""
        self.save_pcd_srv = rospy.Service(
            '~save_pcd', Trigger, self._save_pcd_callback)
        self.save_ply_srv = rospy.Service(
            '~save_ply', Trigger, self._save_ply_callback)
        self.save_npz_srv = rospy.Service(
            '~save_npz', Trigger, self._save_npz_callback)
        self.save_yaml_srv = rospy.Service(
            '~save_yaml', Trigger, self._save_yaml_callback)
    
    def _setup_auto_save(self):
        """Setup auto-save timer"""
        self.auto_save_timer = rospy.Timer(
            rospy.Duration(self.auto_save_interval),
            self._auto_save_callback)
        rospy.loginfo(f"Auto-save enabled every {self.auto_save_interval}s")
    
    def _map_callback(self, msg: PointCloud2):
        """Store latest map"""
        with self.lock:
            self.latest_map = msg
            self.map_header = msg.header
    
    def _parse_pointcloud(self, msg: PointCloud2) -> List[MapPoint]:
        """Parse a PointCloud2 into MapPoints, for either mapper layout.

        Reads only the fields the message actually declares, so the
        ``evidential_map`` cloud (x,y,z,label,confidence and the evidential
        channels) and the ``semantic_map`` cloud (x,y,z,rgb) both work. NaNs are
        filtered on x/y/z only: a NaN in an optional channel must not throw away
        otherwise good geometry.
        """
        available = {f.name for f in msg.fields}
        wanted = ['x', 'y', 'z']
        for name in ('rgb', 'label', 'confidence', *(ch[0] for ch in EVIDENTIAL_CHANNELS)):
            if name in available:
                wanted.append(name)

        if not {'x', 'y', 'z'}.issubset(available):
            rospy.logwarn_throttle(
                5.0, "Cloud has no x/y/z fields (%s) — nothing to save",
                sorted(available))
            return []

        col = {name: i for i, name in enumerate(wanted)}
        has = lambda name: name in col  # noqa: E731

        points = []
        for row in pc2.read_points(msg, field_names=wanted, skip_nans=False):
            x, y, z = row[col['x']], row[col['y']], row[col['z']]
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue

            mp = MapPoint(
                x=float(x), y=float(y), z=float(z),
                label=int(row[col['label']]) if has('label') else 0,
                confidence=self._finite(row[col['confidence']], 0.8)
                if has('confidence') else 0.8,
            )

            if has('rgb'):
                mp.r, mp.g, mp.b = self._unpack_rgb(row[col['rgb']])

            # Evidential channels: kept as None when the cloud lacks them.
            for name, *_ in EVIDENTIAL_CHANNELS:
                if has(name):
                    setattr(mp, name, self._finite(row[col[name]], -1.0 if name == 'nav_cost' else 0.0))

            points.append(mp)

        return points

    @staticmethod
    def _finite(value, default: float) -> float:
        """float(value), or @p default when it is NaN/inf."""
        v = float(value)
        return v if math.isfinite(v) else float(default)

    @staticmethod
    def _unpack_rgb(rgb) -> Tuple[int, int, int]:
        """Unpack a packed RGB field, float-bit-packed (PCL) or plain uint32.

        The mapper writes rgb as UINT32, so read_points hands back an int; PCL
        tools write the same bits as FLOAT32. Both land here.
        """
        if isinstance(rgb, float):
            rgb_int = struct.unpack('I', struct.pack('f', rgb))[0]
        else:
            rgb_int = int(rgb) & 0xFFFFFFFF
        return ((rgb_int >> 16) & 0xFF, (rgb_int >> 8) & 0xFF, rgb_int & 0xFF)

    @staticmethod
    def _present_channels(points: List[MapPoint]) -> Tuple:
        """The EVIDENTIAL_CHANNELS entries this batch actually carries.

        Every point comes from one message, so presence is uniform across the
        batch and the first point decides.
        """
        if not points:
            return ()
        head = points[0]
        return tuple(ch for ch in EVIDENTIAL_CHANNELS
                     if getattr(head, ch[0]) is not None)

    def _get_timestamp_filename(self, extension: str) -> str:
        """Generate filename with timestamp"""
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.output_dir, f"hesfm_map_{timestamp}.{extension}")
    
    def _save_pcd_callback(self, req) -> TriggerResponse:
        """Save map as PCD file"""
        with self.lock:
            if self.latest_map is None:
                return TriggerResponse(success=False, message="No map available")
            
            points = self._parse_pointcloud(self.latest_map)
        
        if not points:
            return TriggerResponse(success=False, message="Empty map")
        
        filepath = self._get_timestamp_filename("pcd")
        
        try:
            self._write_pcd(filepath, points)
            rospy.loginfo(f"Saved PCD map to {filepath}")
            return TriggerResponse(success=True, message=f"Saved to {filepath}")
        except Exception as e:
            return TriggerResponse(success=False, message=str(e))
    
    def _write_pcd(self, filepath: str, points: List[MapPoint]):
        """Write points to PCD file, appending whichever evidential channels
        the source cloud carried."""
        channels = self._present_channels(points)

        names = ['x', 'y', 'z', 'rgb', 'label', 'confidence']
        types = ['F', 'F', 'F', 'U', 'U', 'F']
        for _attr, field_name, type_letter, _dtype in channels:
            names.append(field_name)
            types.append(type_letter)

        with open(filepath, 'w') as f:
            # Header
            f.write("# .PCD v0.7 - HESFM Semantic Map\n")
            f.write("VERSION 0.7\n")
            f.write("FIELDS " + " ".join(names) + "\n")
            f.write("SIZE " + " ".join(["4"] * len(names)) + "\n")
            f.write("TYPE " + " ".join(types) + "\n")
            f.write("COUNT " + " ".join(["1"] * len(names)) + "\n")
            f.write(f"WIDTH {len(points)}\n")
            f.write("HEIGHT 1\n")
            f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
            f.write(f"POINTS {len(points)}\n")
            f.write("DATA ascii\n")

            # Data
            for p in points:
                rgb_packed = (p.r << 16) | (p.g << 8) | p.b
                row = [f"{p.x:.6f}", f"{p.y:.6f}", f"{p.z:.6f}",
                       str(rgb_packed), str(p.label), f"{p.confidence:.4f}"]
                for attr, _field_name, _type_letter, _dtype in channels:
                    row.append(f"{getattr(p, attr):.4f}")
                f.write(" ".join(row) + "\n")
    
    def _save_ply_callback(self, req) -> TriggerResponse:
        """Save map as PLY file"""
        with self.lock:
            if self.latest_map is None:
                return TriggerResponse(success=False, message="No map available")
            
            points = self._parse_pointcloud(self.latest_map)
        
        if not points:
            return TriggerResponse(success=False, message="Empty map")
        
        filepath = self._get_timestamp_filename("ply")
        
        try:
            self._write_ply(filepath, points)
            rospy.loginfo(f"Saved PLY map to {filepath}")
            return TriggerResponse(success=True, message=f"Saved to {filepath}")
        except Exception as e:
            return TriggerResponse(success=False, message=str(e))
    
    def _write_ply(self, filepath: str, points: List[MapPoint]):
        """Write points to PLY file, with the evidential channels present."""
        channels = self._present_channels(points)
        with open(filepath, 'w') as f:
            # Header
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("property int label\n")
            f.write("property float confidence\n")
            for _attr, field_name, _type_letter, _dtype in channels:
                f.write(f"property float {field_name}\n")
            f.write("end_header\n")

            # Data
            for p in points:
                row = [f"{p.x:.6f}", f"{p.y:.6f}", f"{p.z:.6f}",
                       str(p.r), str(p.g), str(p.b),
                       str(p.label), f"{p.confidence:.4f}"]
                for attr, _field_name, _type_letter, _dtype in channels:
                    row.append(f"{getattr(p, attr):.4f}")
                f.write(" ".join(row) + "\n")
    
    def _save_npz_callback(self, req) -> TriggerResponse:
        """Save map as NPZ file"""
        with self.lock:
            if self.latest_map is None:
                return TriggerResponse(success=False, message="No map available")
            
            points = self._parse_pointcloud(self.latest_map)
        
        if not points:
            return TriggerResponse(success=False, message="Empty map")
        
        filepath = self._get_timestamp_filename("npz")
        
        try:
            # Convert to numpy arrays
            positions = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
            labels = np.array([p.label for p in points], dtype=np.int32)
            confidences = np.array([p.confidence for p in points], dtype=np.float32)
            colors = np.array([[p.r, p.g, p.b] for p in points], dtype=np.uint8)

            arrays = dict(
                positions=positions,
                labels=labels,
                confidences=confidences,
                colors=colors,
                frame_id=self.map_header.frame_id if self.map_header else "map",
            )

            # Evidential channels, only when the source cloud carried them.
            channels = self._present_channels(points)
            for attr, field_name, _type_letter, dtype in channels:
                arrays[field_name] = np.array(
                    [getattr(p, attr) for p in points], dtype=dtype)
            # Plain unicode array, so np.load works without allow_pickle.
            arrays['evidential_channels'] = np.array(
                [ch[1] for ch in channels], dtype='U16')

            np.savez_compressed(filepath, **arrays)
            
            rospy.loginfo(f"Saved NPZ map to {filepath}")
            return TriggerResponse(success=True, message=f"Saved to {filepath}")
        except Exception as e:
            return TriggerResponse(success=False, message=str(e))
    
    def _save_yaml_callback(self, req) -> TriggerResponse:
        """Save map metadata as YAML with binary data"""
        with self.lock:
            if self.latest_map is None:
                return TriggerResponse(success=False, message="No map available")
            
            points = self._parse_pointcloud(self.latest_map)
        
        if not points:
            return TriggerResponse(success=False, message="Empty map")
        
        filepath = self._get_timestamp_filename("yaml")
        
        try:
            # Metadata
            metadata = {
                'format': 'hesfm_semantic_map',
                'version': '1.0',
                'frame_id': self.map_header.frame_id if self.map_header else "map",
                'num_points': len(points),
                'timestamp': rospy.Time.now().to_sec(),
                'data_file': os.path.basename(filepath).replace('.yaml', '.bin')
            }
            
            # Compute statistics
            labels = [p.label for p in points]
            unique_labels, counts = np.unique(labels, return_counts=True)
            metadata['class_distribution'] = {int(l): int(c) for l, c in zip(unique_labels, counts)}
            metadata['mean_confidence'] = float(np.mean([p.confidence for p in points]))

            # Describe the .bin layout so it is actually decodable, and record
            # which evidential channels made it in.
            channels = self._present_channels(points)
            metadata['binary_struct'] = self._binary_format(channels)
            metadata['binary_fields'] = (
                ['x', 'y', 'z', 'label', 'confidence', 'r', 'g', 'b']
                + [ch[1] for ch in channels])
            metadata['evidential_channels'] = [ch[1] for ch in channels]
            for attr, field_name, _type_letter, _dtype in channels:
                values = np.array([getattr(p, attr) for p in points],
                                  dtype=np.float64)
                metadata[f'mean_{field_name}'] = float(np.mean(values))
            
            # Save YAML
            with open(filepath, 'w') as f:
                yaml.dump(metadata, f, default_flow_style=False)
            
            # Save binary data
            bin_filepath = filepath.replace('.yaml', '.bin')
            self._write_binary(bin_filepath, points)
            
            rospy.loginfo(f"Saved YAML map to {filepath}")
            return TriggerResponse(success=True, message=f"Saved to {filepath}")
        except Exception as e:
            return TriggerResponse(success=False, message=str(e))
    
    @staticmethod
    def _binary_format(channels: Tuple) -> str:
        """struct format for _write_binary, given the present channels.

        Base record: x, y, z (float32), label (int32), confidence (float32),
        r, g, b (uint8); then one float32 per evidential channel. '=' keeps it
        packed with no padding, so the record size is predictable.
        """
        return '=fffifBBB' + 'f' * len(channels)

    def _write_binary(self, filepath: str, points: List[MapPoint]):
        """Write points to binary file.

        The layout is recorded in the companion YAML as ``binary_struct`` /
        ``binary_fields``; it grows by one float32 per evidential channel the
        source cloud carried.
        """
        channels = self._present_channels(points)
        fmt = self._binary_format(channels)
        with open(filepath, 'wb') as f:
            for p in points:
                values = [p.x, p.y, p.z, p.label, p.confidence, p.r, p.g, p.b]
                values.extend(float(getattr(p, ch[0])) for ch in channels)
                f.write(struct.pack(fmt, *values))
    
    def _auto_save_callback(self, event):
        """Auto-save callback"""
        if self.latest_map is not None:
            self._save_npz_callback(None)
    
    def run(self):
        """Main loop"""
        rospy.spin()


def main():
    try:
        node = MapSaverNode()
        node.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
