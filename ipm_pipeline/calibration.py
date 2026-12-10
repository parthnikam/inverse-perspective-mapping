"""Camera calibration, static/dynamic TF loading, and 3D rotation utilities."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_above_ground: float
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    gps_to_cam_fwd: float
    gps_to_cam_left: float


def rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 1e-12 else 0.0
    x, y, z, w = qx, qy, qz, qw
    return np.array(
        [
            [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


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


def _infer_mask_dimensions(data_root: Path) -> tuple[int, int]:
    mask_dir = data_root / "camera_mask"
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in sorted(mask_dir.glob(ext)):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return int(img.shape[1]), int(img.shape[0])
    return 1920, 1080


def resolve_camera_config(
    data_root: Path,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    cam_height: float = 0.72,
    cam_pitch: float = 0.0,
    cam_yaw: float = 0.0,
    cam_roll: float = 0.0,
) -> CameraConfig:
    """Resolve camera intrinsics from CLI overrides, calibration.json, or fallback defaults."""
    width, height = _infer_mask_dimensions(data_root)
    calib_path = data_root / "camera_info" / "calibration.json"

    k_fx = k_fy = k_cx = k_cy = 0.0
    if calib_path.is_file():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        width = int(calib.get("width") or width)
        height = int(calib.get("height") or height)
        k = calib.get("K", [])
        if len(k) >= 9 and float(k[0]) > 0.0 and float(k[4]) > 0.0:
            k_fx, k_fy, k_cx, k_cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])

    vggt_path = data_root / "camera_info" / "intrinsics_vggt.json"
    if (k_fx == 0.0 or k_fy == 0.0) and vggt_path.is_file():
        rep = json.loads(vggt_path.read_text(encoding="utf-8"))
        cam_entry = rep.get("cameras", {}).get("front") or rep
        if float(cam_entry.get("fx", 0.0)) > 0.0:
            k_fx = float(cam_entry["fx"])
            k_fy = float(cam_entry["fy"])
            k_cx = float(cam_entry.get("cx", width * 0.5))
            k_cy = float(cam_entry.get("cy", height * 0.5))

    if k_fx == 0.0 or k_fy == 0.0:
        # Calibrated multi-frame 16:9 webcam fallback scaled to target image size
        k_fx = 1549.54 * (width / 1920.0)
        k_fy = 1536.92 * (height / 1080.0)
        k_cx = width * 0.5
        k_cy = height * 0.5

    final_fx = float(fx) if fx is not None else k_fx
    final_fy = float(fy) if fy is not None else k_fy
    final_cx = float(cx) if cx is not None else (k_cx if k_cx > 0.0 else width * 0.5)
    final_cy = float(cy) if cy is not None else (k_cy if k_cy > 0.0 else height * 0.5)

    tf_static = load_tf_static(data_root / "tf" / "tf_static.csv")
    t_vg = tf_static.get(("velodyne", "gps_link"), (np.array([-1.85, 0.0, -0.535]), np.zeros(4)))[0]
    t_vc = tf_static.get(("velodyne", "camera_link"), (np.array([0.90, 0.0, -1.40]), np.zeros(4)))[0]

    return CameraConfig(
        width=width,
        height=height,
        fx=final_fx,
        fy=final_fy,
        cx=final_cx,
        cy=final_cy,
        height_above_ground=cam_height,
        pitch_deg=cam_pitch,
        yaw_deg=cam_yaw,
        roll_deg=cam_roll,
        gps_to_cam_fwd=float(t_vc[0] - t_vg[0]),
        gps_to_cam_left=float(t_vc[1] - t_vg[1]),
    )
