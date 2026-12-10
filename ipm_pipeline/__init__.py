"""Modular GPS+IMU-backed IPM and LiDAR top-down mapping package."""

from .calibration import (
    CameraConfig,
    load_tf_static,
    load_velodyne_transform,
    resolve_camera_config,
    rot_x,
    rot_y,
    rot_z,
)
from .fusion import FusedTrajectory, load_gps_enu, parse_timestamp_s
from .ipm_mapper import build_ipm_road_map, project_frame_ipm, stylize_green_black
from .lidar_mapper import (
    build_lidar_and_overlay,
    create_aligned_overlay,
    load_pcd_xyzi,
    remap_ipm_to_lidar_grid,
    render_lidar_topdown,
)

__all__ = [
    "CameraConfig",
    "FusedTrajectory",
    "build_ipm_road_map",
    "build_lidar_and_overlay",
    "create_aligned_overlay",
    "load_gps_enu",
    "load_pcd_xyzi",
    "load_tf_static",
    "load_velodyne_transform",
    "parse_timestamp_s",
    "project_frame_ipm",
    "remap_ipm_to_lidar_grid",
    "render_lidar_topdown",
    "resolve_camera_config",
    "rot_x",
    "rot_y",
    "rot_z",
    "stylize_green_black",
]
