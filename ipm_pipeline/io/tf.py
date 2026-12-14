"""Legacy/optional ROS tf.csv and tf_static.csv loaders producing Transform3D / SensorRig."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..geometry import Transform3D, quat_to_rot
from ..types import SensorRig


def load_tf_static(path: Path) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load static transforms keyed by (parent_frame, child_frame)."""
    transforms: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if not path.is_file():
        return transforms
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parent = row.get("parent_frame", "").strip().lstrip("/")
            child = row.get("child_frame", "").strip().lstrip("/")
            if not parent or not child:
                continue
            t = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
            q = np.array(
                [float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])],
                dtype=np.float64,
            )
            transforms[(parent, child)] = (t, q)
    return transforms


def load_velodyne_transform(tf_path: Path, tf_static_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load base_link -> velodyne (R_bv, t_bv) and gps_link offset in base_link."""
    t_bv = np.array([0.0, 0.0, 1.97], dtype=np.float64)
    q_bv = (0.0, 0.0, 0.0, 1.0)
    found = False

    if tf_path.is_file():
        with tf_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                p = row.get("parent_frame", "").strip().lstrip("/")
                c = row.get("child_frame", "").strip().lstrip("/")
                if p == "base_link" and c == "velodyne":
                    t_bv = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
                    q_bv = (float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"]))
                    found = True
                    break

    tf_static = load_tf_static(tf_static_path)
    if not found and ("base_link", "velodyne") in tf_static:
        t_bv, q_arr = tf_static[("base_link", "velodyne")]
        q_bv = tuple(float(v) for v in q_arr)

    r_bv = quat_to_rot(*q_bv)
    t_vg = tf_static.get(("velodyne", "gps_link"), (np.array([-1.85, 0.0, -0.535]), np.zeros(4)))[0]
    gps_in_base = t_bv + r_bv @ t_vg
    return r_bv, t_bv, gps_in_base


def build_sensor_rig_from_tf(
    tf_dir: Path,
    *,
    camera_names: tuple[str, ...] = ("front",),
    default_cam_height_m: float = 0.72,
) -> SensorRig:
    """Build a SensorRig from tf/tf.csv and tf/tf_static.csv for backward compatibility."""
    tf_path = tf_dir / "tf.csv"
    tf_static_path = tf_dir / "tf_static.csv"
    r_bv, t_bv, gps_in_base = load_velodyne_transform(tf_path, tf_static_path)
    tf_static = load_tf_static(tf_static_path)

    t_base_lidar = Transform3D(R=r_bv, t=t_bv)
    t_vg, q_vg = tf_static.get(
        ("velodyne", "gps_link"),
        (np.array([-1.85, 0.0, -0.535]), np.array([0.0, 0.0, 0.0, 1.0])),
    )
    t_base_gps = Transform3D(R=r_bv @ quat_to_rot(*q_vg), t=gps_in_base)

    camera_transforms: dict[str, Transform3D] = {}
    camera_heights: dict[str, float] = {}
    camera_links: dict[str, str] = {}
    t_vc_default = (np.array([0.90, 0.0, -1.40]), np.array([0.0, 0.0, 0.0, 1.0]))
    for cam_name in camera_names:
        key_candidates = [
            ("base_link", f"{cam_name}_camera_link"),
            ("base_link", f"camera_{cam_name}_link"),
            ("velodyne", f"{cam_name}_camera_link"),
            ("velodyne", "camera_link"),
            ("base_link", "camera_link"),
        ]
        t_cam = None
        chosen_link = f"{cam_name}_camera_link"
        for p, c in key_candidates:
            if (p, c) in tf_static:
                t_off, q_off = tf_static[(p, c)]
                tr = Transform3D.from_xyz_quat(t_off, q_off)
                t_cam = tr if p == "base_link" else t_base_lidar.compose(tr)
                chosen_link = c
                break
        if t_cam is None:
            t_off, q_off = t_vc_default
            t_cam = t_base_lidar.compose(Transform3D.from_xyz_quat(t_off, q_off))
        camera_transforms[cam_name] = t_cam
        camera_heights[cam_name] = default_cam_height_m
        camera_links[cam_name] = chosen_link

    return SensorRig(
        base_link="base_link",
        T_base_gps=t_base_gps,
        T_base_lidar=t_base_lidar,
        camera_transforms=camera_transforms,
        camera_heights=camera_heights,
        camera_links=camera_links,
        has_lidar=(("base_link", "velodyne") in tf_static or tf_path.is_file()),
    )
