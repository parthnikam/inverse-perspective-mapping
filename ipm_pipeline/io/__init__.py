"""Pluggable I/O adapters for URDF, TF CSVs, camera intrinsics, datasets, and point clouds."""

from .calibration import build_camera_config, resolve_camera_intrinsics
from .datasets import (
    find_sensor_csv,
    infer_image_dimensions,
    list_mask_files,
    load_gps_csv,
    load_imu_csv,
    parse_timestamp_s,
    read_grayscale_mask,
    write_image,
    write_json,
)
from .pointcloud import PointCloudStreamWriter, load_labeled_pointcloud, load_pcd_xyzi
from .tf import build_sensor_rig_from_tf, load_tf_static, load_velodyne_transform
from .urdf import URDFTree, build_sensor_rig_from_urdf, infer_cam_convention_from_link

__all__ = [
    "PointCloudStreamWriter",
    "URDFTree",
    "build_camera_config",
    "build_sensor_rig_from_tf",
    "build_sensor_rig_from_urdf",
    "find_sensor_csv",
    "infer_cam_convention_from_link",
    "infer_image_dimensions",
    "list_mask_files",
    "load_gps_csv",
    "load_imu_csv",
    "load_labeled_pointcloud",
    "load_pcd_xyzi",
    "load_tf_static",
    "load_velodyne_transform",
    "parse_timestamp_s",
    "read_grayscale_mask",
    "resolve_camera_intrinsics",
    "write_image",
    "write_json",
]
