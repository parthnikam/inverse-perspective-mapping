#!/usr/bin/env python3
"""Interactive 3D test player: visualize the gocart, live BEV road construction, and LiDAR ground overlay."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from clean_gps_altitude import clean_altitude_series
from ipm_pipeline import (
    FusedTrajectory,
    IPMGridAccumulator,
    SensorRig,
    calibrate_camera_extrinsics_from_lidar,
    calibrate_camera_heights_from_lidar,
    detect_chassis_occlusion_mask,
    extract_drivable_mask_from_ipm,
    fit_local_ground_plane,
    level_points_to_enu,
    load_fused_trajectory,
    load_ipm_raster_and_grid,
    load_labeled_pointcloud,
    load_pcd_xyzi,
    load_sensor_rig,
    parse_timestamp_s,
    rot_x,
    rot_y,
    rot_z,
    segment_ground_ransac_csf,
    stylize_green_black,
    transform_scan_to_level,
)
from ipm_pipeline.cli import (
    add_csf_ransac_args,
    add_ipm_args,
    collect_camera_mask_dirs,
    resolve_camera_inputs_from_args,
)
from ipm_pipeline.io import find_sensor_csv, list_mask_files, load_gps_csv, read_grayscale_mask, write_image, write_json
from ipm_pipeline.ipm import compute_motion_frame_weight, default_min_seen_weight
from ipm_pipeline.pipelines import _build_lidar_ground_plane_lookup

LIGHT_GREEN_RGB = np.array([0.52, 0.96, 0.56], dtype=np.float64)
LIGHT_GREEN_BGR = (143, 245, 133)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    n = float(np.linalg.norm(axis))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis / n
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def orbit_camera_extrinsic(
    extrinsic: np.ndarray,
    pivot_dist: float,
    dx: float,
    dy: float,
    sens: float = 0.0055,
) -> np.ndarray:
    """Return a rotated 4x4 world-to-camera extrinsic orbiting around the lookat pivot (Z-up turntable)."""
    out = np.asarray(extrinsic, dtype=np.float64).copy()
    R_raw = out[:3, :3]
    t_raw = out[:3, 3]
    cam_pos = -np.linalg.solve(R_raw, t_raw)

    # Ensure strictly orthonormal OpenCV camera frame [right; down; fwd] even if caller didn't orthogonalize
    cam_fwd = R_raw[2, :] / max(float(np.linalg.norm(R_raw[2, :])), 1e-12)
    cam_right = np.cross(-R_raw[1, :], cam_fwd)
    rn = float(np.linalg.norm(cam_right))
    if rn < 1e-8:
        cam_right = R_raw[0, :] / max(float(np.linalg.norm(R_raw[0, :])), 1e-12)
    else:
        cam_right = cam_right / rn
    cam_down = np.cross(cam_fwd, cam_right)
    R = np.vstack((cam_right, cam_down, cam_fwd))

    pivot = cam_pos + float(pivot_dist) * cam_fwd
    yaw_delta = -float(dx) * sens

    cur_elev = math.asin(float(np.clip(-cam_fwd[2], -0.9999, 0.9999)))
    max_elev = math.radians(88.0)
    desired_pitch = float(dy) * sens
    if cur_elev - desired_pitch > max_elev:
        desired_pitch = cur_elev - max_elev
    elif cur_elev - desired_pitch < -max_elev:
        desired_pitch = cur_elev + max_elev

    q_yaw = rot_z(yaw_delta)
    q_pitch = _rodrigues(q_yaw @ cam_right, desired_pitch)
    q_orb = q_pitch @ q_yaw

    cam_new = pivot + q_orb @ (cam_pos - pivot)
    R_new = R @ q_orb.T
    out[:3, :3] = R_new
    out[:3, 3] = -R_new @ cam_new
    return out


def orbit_lookat_pose(
    eye: np.ndarray,
    center: np.ndarray,
    up: np.ndarray,
    dx: float,
    dy: float,
    sens: float = 0.0055,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orbit an OpenGL/SceneWidget (eye, center, up) camera around `center` using pcl_viewer turntable rules."""
    fwd = center - eye
    dist = max(float(np.linalg.norm(fwd)), 1e-4)
    fwd = fwd / dist
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-8:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        rn = max(float(np.linalg.norm(right)), 1e-8)
    right = right / rn
    cam_up = np.cross(right, fwd)

    R_cv = np.vstack((right, -cam_up, fwd))
    E_cv = np.eye(4, dtype=np.float64)
    E_cv[:3, :3] = R_cv
    E_cv[:3, 3] = -R_cv @ eye

    E_new = orbit_camera_extrinsic(E_cv, dist, dx, dy, sens=sens)
    R_new = E_new[:3, :3]
    eye_new = -R_new.T @ E_new[:3, 3]
    fwd_new = R_new[2, :] / max(float(np.linalg.norm(R_new[2, :])), 1e-12)
    up_new = -R_new[1, :] / max(float(np.linalg.norm(R_new[1, :])), 1e-12)
    center_new = eye_new + dist * fwd_new
    return eye_new, center_new, up_new


def pan_lookat_pose(
    eye: np.ndarray,
    center: np.ndarray,
    up: np.ndarray,
    dx: float,
    dy: float,
    dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pan an OpenGL (eye, center, up) camera parallel to the image plane scaled smoothly by pivot distance."""
    fwd = center - eye
    fn = max(float(np.linalg.norm(fwd)), 1e-8)
    fwd = fwd / fn
    right = np.cross(fwd, up)
    rn = max(float(np.linalg.norm(right)), 1e-8)
    right = right / rn
    cam_up = np.cross(right, fwd)
    step = max(0.0014 * float(dist), 0.004)
    delta = -(float(dx) * step) * right + (float(dy) * step) * cam_up
    return eye + delta, center + delta


def roll_lookat_pose(eye: np.ndarray, center: np.ndarray, up: np.ndarray, theta: float) -> np.ndarray:
    """Roll an OpenGL camera's up vector around its viewing ray."""
    fwd = center - eye
    fn = max(float(np.linalg.norm(fwd)), 1e-8)
    fwd = fwd / fn
    return _rodrigues(fwd, theta) @ up


def fit_bgr_into_panel(
    bgr: np.ndarray,
    panel_w: int,
    panel_h: int,
    *,
    bg_bgr: tuple[int, int, int] = (14, 16, 20),
) -> np.ndarray:
    """Letterbox a BGR image cleanly into (panel_h, panel_w, 3) RGB uint8 preserving exact aspect ratio."""
    pw = max(int(panel_w), 16)
    ph = max(int(panel_h), 16)
    h, w = bgr.shape[:2]
    scale = min(float(pw) / max(w, 1), float(ph) / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.full((ph, pw, 3), bg_bgr, dtype=np.uint8)
    y0 = max(0, (ph - nh) // 2)
    x0 = max(0, (pw - nw) // 2)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def _blue_height_colormap(z_vals: np.ndarray) -> np.ndarray:
    """Map Z values (m) to a dark-blue to light-blue RGB [0, 1] gradient."""
    if len(z_vals) == 0:
        return np.empty((0, 3), dtype=np.float64)
    z_lo = float(np.percentile(z_vals, 2))
    z_hi = max(z_lo + 0.5, float(np.percentile(z_vals, 98)))
    t = np.clip((z_vals - z_lo) / (z_hi - z_lo), 0.0, 1.0)
    dark = np.array([0.05, 0.14, 0.48], dtype=np.float64)
    light = np.array([0.58, 0.88, 1.00], dtype=np.float64)
    return dark[None, :] + t[:, None] * (light - dark)[None, :]


def _build_stitched_cloud_from_scans(
    lidar_dir: Path,
    rig: SensorRig,
    traj: FusedTrajectory,
    *,
    stride: int = 2,
    max_scans: int | None = None,
    min_range: float = 1.5,
    max_range: float = 35.0,
    use_dyn_attitude: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble raw .pcd scans into one ENU point cloud colored dark-blue to light-blue by height."""
    pcds = sorted(lidar_dir.glob("*.pcd"))[::stride]
    if max_scans is not None:
        pcds = pcds[:max_scans]
    if not pcds:
        raise FileNotFoundError(f"No .pcd files found in {lidar_dir}")

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
    min_r2 = min_range ** 2
    max_r2 = max_range ** 2

    chunks: list[np.ndarray] = []
    for idx, pcd_path in enumerate(pcds):
        ts = parse_timestamp_s(pcd_path)
        if ts < t_start or ts > t_end:
            continue
        pts_xyzi = load_pcd_xyzi(pcd_path)
        if len(pts_xyzi) == 0:
            continue
        e, n, yaw, dyn_roll, dyn_pitch = traj.pose_at(ts)
        if not use_dyn_attitude:
            dyn_roll, dyn_pitch = 0.0, 0.0
        pts_level = transform_scan_to_level(
            pts_xyzi[:, :3], rig.T_base_lidar, rig.gps_in_base, dyn_roll, dyn_pitch
        )
        a_g, b_g, c_g = fit_local_ground_plane(pts_level)
        z_rel = pts_level[:, 2] - (a_g * pts_level[:, 0] + b_g * pts_level[:, 1] + c_g)
        r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
        keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= -0.5)
        if not np.any(keep):
            continue
        we, wn = level_points_to_enu(pts_level[keep], e, n, yaw)
        chunks.append(np.column_stack((we, wn, z_rel[keep])).astype(np.float32))
        if (idx + 1) % 200 == 0:
            print(f"[LiDAR] Loaded {idx + 1}/{len(pcds)} scans...")

    if not chunks:
        raise RuntimeError("No LiDAR scans overlapped GPS/IMU timestamps.")
    xyz = np.concatenate(chunks, axis=0)
    labels = np.zeros(len(xyz), dtype=np.uint32)
    return xyz, labels


def _load_static_pointcloud(
    pcd_path: Path | None,
    data_dir: Path,
    rig: SensorRig | None,
    traj: FusedTrajectory,
    *,
    voxel_size: float,
    stride: int,
    max_scans: int | None,
    use_dyn_attitude: bool,
    apply_static_ground_green: bool,
) -> tuple[o3d.geometry.PointCloud, np.ndarray, np.ndarray]:
    """Load pre-stitched .pcd/.ply or build from raw scans; return (pcd, blue_colors, labels)."""
    if pcd_path is not None:
        print(f"[Load] Reading point cloud: {pcd_path}")
        xyz, _, labels, rgb = load_labeled_pointcloud(pcd_path)
        finite = np.isfinite(xyz).all(axis=1)
        xyz = xyz[finite]
        labels = labels[finite]
        rgb = rgb[finite] if len(rgb) == len(finite) else np.zeros((len(xyz), 3), dtype=np.uint8)
        if len(xyz) == 0:
            raise RuntimeError(f"Point cloud is empty: {pcd_path}")
        rgb_i = rgb.astype(np.int16)
        green_rgb = (rgb_i[:, 1] - rgb_i[:, 0] > 35) & (rgb_i[:, 1] - rgb_i[:, 2] > 35)
        if not np.any(labels > 0) and np.any(green_rgb):
            labels = green_rgb.astype(np.uint32)
    else:
        if rig is None:
            raise ValueError("Provide either --pcd <file.pcd> or --urdf/--tf-dir to stitch raw scans.")
        lidar_dir = data_dir / "lidar"
        xyz, labels = _build_stitched_cloud_from_scans(
            lidar_dir, rig, traj, stride=stride, max_scans=max_scans, use_dyn_attitude=use_dyn_attitude
        )
        rgb = np.zeros((len(xyz), 3), dtype=np.uint8)

    if voxel_size > 0.0:
        from ipm_pipeline import voxel_downsample_cloud

        zeros_f = np.zeros(len(xyz), dtype=np.float32)
        xyz, _, labels, v_rgb = voxel_downsample_cloud(xyz, zeros_f, labels, rgb, voxel_size)
        if len(v_rgb) == len(xyz):
            v_i = v_rgb.astype(np.int16)
            v_green = (v_i[:, 1] - v_i[:, 0] > 25) & (v_i[:, 1] - v_i[:, 2] > 25)
            labels = np.where((labels > 0) | v_green, 1, 0).astype(np.uint32)

    blue_colors = _blue_height_colormap(xyz[:, 2])
    colors = blue_colors.copy()
    if apply_static_ground_green and np.any(labels > 0):
        colors[labels > 0] = LIGHT_GREEN_RGB

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    print(f"[Scene] Ready: {len(pcd.points):,} points in 3D view.")
    return pcd, blue_colors, labels


def _create_gocart_mesh() -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Create a recognizable 3D gocart mesh in local base_link coords (+X fwd, +Y left, +Z up)."""
    parts: list[o3d.geometry.TriangleMesh] = []

    chassis = o3d.geometry.TriangleMesh.create_box(1.50, 0.90, 0.22)
    chassis.translate([-0.75, -0.45, 0.14])
    chassis.paint_uniform_color([0.98, 0.45, 0.10])
    parts.append(chassis)

    nose = o3d.geometry.TriangleMesh.create_cone(radius=0.22, height=0.55)
    nose.rotate(rot_y(math.pi / 2.0), center=(0.0, 0.0, 0.0))
    nose.translate([0.75, 0.0, 0.25])
    nose.paint_uniform_color([0.10, 0.90, 0.95])
    parts.append(nose)

    mast = o3d.geometry.TriangleMesh.create_cylinder(radius=0.08, height=0.35)
    mast.translate([0.0, 0.0, 0.50])
    mast.paint_uniform_color([0.20, 0.70, 1.00])
    parts.append(mast)

    r_wheel_align = rot_x(math.pi / 2.0)
    for wx in (-0.52, 0.52):
        for wy in (-0.50, 0.50):
            wheel = o3d.geometry.TriangleMesh.create_cylinder(radius=0.16, height=0.12)
            wheel.rotate(r_wheel_align, center=(0.0, 0.0, 0.0))
            wheel.translate([wx, wy, 0.16])
            wheel.paint_uniform_color([0.18, 0.18, 0.20])
            parts.append(wheel)

    combined = parts[0]
    for p in parts[1:]:
        combined += p
    combined.compute_vertex_normals()
    base_vertices = np.asarray(combined.vertices, dtype=np.float64).copy()
    return combined, base_vertices


def _sample_trajectory(
    traj: FusedTrajectory,
    rig: SensorRig | None,
    pcd_xyz: np.ndarray,
    *,
    dt: float,
    z_offset: float,
    use_dyn_attitude: bool,
    flat_z: bool = False,
    gps_alt_rel: tuple[np.ndarray, np.ndarray] | None = None,
    is_ground: np.ndarray | None = None,
    z_ground_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample timestamped (t, xyz_enu, yaw, roll, pitch) poses for the gocart base_link."""
    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
    timestamps = np.arange(t_start, t_end, dt, dtype=np.float64)
    if len(timestamps) == 0:
        timestamps = np.array([t_start], dtype=np.float64)

    gps_xy = rig.gps_in_base[:2] if rig is not None else np.zeros(2, dtype=np.float64)
    poses_xyz = np.empty((len(timestamps), 3), dtype=np.float64)
    yaws = np.empty(len(timestamps), dtype=np.float64)
    rolls = np.empty(len(timestamps), dtype=np.float64)
    pitches = np.empty(len(timestamps), dtype=np.float64)

    has_csf_z = (
        is_ground is not None
        and z_ground_ref is not None
        and len(z_ground_ref) == len(pcd_xyz)
        and bool(np.any(is_ground))
    )
    if not flat_z and gps_alt_rel is None:
        from scipy.spatial import cKDTree  # type: ignore

        if has_csf_z:
            assert is_ground is not None and z_ground_ref is not None
            ref_pts = pcd_xyz[is_ground, :2]
            ref_z_arr = z_ground_ref[is_ground]
            if len(ref_pts) > 300_000:
                step = max(1, len(ref_pts) // 300_000)
                ref_pts = ref_pts[::step]
                ref_z_arr = ref_z_arr[::step]
            xy_tree = cKDTree(ref_pts)
        else:
            xy_tree = cKDTree(pcd_xyz[:, :2])
            ref_z_arr = None
        raw_z = np.empty(len(timestamps), dtype=np.float64)
    else:
        xy_tree = None
        ref_z_arr = None
        raw_z = None

    for i, t in enumerate(timestamps):
        e, n, yaw, roll, pitch = traj.pose_at(float(t))
        if not use_dyn_attitude:
            roll, pitch = 0.0, 0.0
        cy, sy = math.cos(yaw), math.sin(yaw)
        base_e = e - (cy * gps_xy[0] - sy * gps_xy[1])
        base_n = n - (sy * gps_xy[0] + cy * gps_xy[1])

        if xy_tree is not None and raw_z is not None:
            if ref_z_arr is not None:
                idxs = xy_tree.query_ball_point([base_e, base_n], r=2.5)
                if len(idxs) < 5:
                    _, idxs = xy_tree.query([base_e, base_n], k=min(16, len(ref_z_arr)))
                raw_z[i] = float(np.median(ref_z_arr[idxs]))
            else:
                idxs = xy_tree.query_ball_point([base_e, base_n], r=3.0)
                if len(idxs) < 10:
                    _, idxs = xy_tree.query([base_e, base_n], k=min(40, len(pcd_xyz)))
                raw_z[i] = float(np.percentile(pcd_xyz[idxs, 2], 10))

        poses_xyz[i] = [base_e, base_n, z_offset]
        yaws[i] = yaw
        rolls[i] = roll
        pitches[i] = pitch

    if flat_z:
        poses_xyz[:, 2] = z_offset
    elif gps_alt_rel is not None:
        t_gps, z_gps = gps_alt_rel
        poses_xyz[:, 2] = np.interp(timestamps, t_gps, z_gps) + z_offset
    elif raw_z is not None:
        clean_z, _ = clean_altitude_series(
            timestamps,
            raw_z,
            window_s=15.0,
            threshold_m=0.35,
            max_step_m=0.30,
            max_vert_speed=1.0,
            smooth_s=0.4,
        )
        poses_xyz[:, 2] = clean_z + z_offset

    return timestamps, poses_xyz, yaws, rolls, pitches


def _render_blue_lidar_topdown_bg(
    pcd_xyz: np.ndarray,
    e_min: float,
    n_max: float,
    resolution: float,
    n_rows: int,
    n_cols: int,
) -> tuple[np.ndarray, int, int, int, int]:
    """Render static 2D top-down LiDAR map in dark-blue to light-blue height gradient on the IPM grid."""
    cols = np.rint((pcd_xyz[:, 0] - e_min) / resolution).astype(np.int64)
    rows = np.rint((n_max - pcd_xyz[:, 1]) / resolution).astype(np.int64)
    inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    rows_in = rows[inside]
    cols_in = cols[inside]
    z_in = pcd_xyz[inside, 2]

    pad = max(10, int(round(2.0 / resolution)))
    r0 = max(0, int(rows_in.min()) - pad) if len(rows_in) else 0
    r1 = min(n_rows, int(rows_in.max()) + pad + 1) if len(rows_in) else n_rows
    c0 = max(0, int(cols_in.min()) - pad) if len(cols_in) else 0
    c1 = min(n_cols, int(cols_in.max()) + pad + 1) if len(cols_in) else n_cols

    ch = r1 - r0
    cw = c1 - c0
    max_z = np.full((ch, cw), -1e6, dtype=np.float32)
    occupied = np.zeros((ch, cw), dtype=bool)
    if len(rows_in):
        lr = rows_in - r0
        lc = cols_in - c0
        flat = lr * cw + lc
        np.maximum.at(max_z.reshape(-1), flat, z_in.astype(np.float32))
        occupied.reshape(-1)[flat] = True

    bg_bgr = np.full((ch, cw, 3), (20, 14, 10), dtype=np.uint8)
    if np.any(occupied):
        occ_z = max_z[occupied]
        rgb_occ = _blue_height_colormap(occ_z)
        bgr_occ = np.clip(np.rint(rgb_occ[:, ::-1] * 255.0), 0, 255).astype(np.uint8)
        bg_bgr[occupied] = bgr_occ
    return bg_bgr, r0, r1, c0, c1


def _reset_overlay_geom(
    ipm_sheet_pcd: o3d.geometry.PointCloud,
    ipm_outline_ls: o3d.geometry.LineSet,
    anchor: np.ndarray,
) -> None:
    """Keep tiny valid dummy geometry in Open3D containers when overlay is empty/hidden."""
    ipm_sheet_pcd.points = o3d.utility.Vector3dVector([anchor - np.array([0.0, 0.0, 0.03])])
    ipm_sheet_pcd.colors = o3d.utility.Vector3dVector([[0.14, 0.52, 0.22]])
    ipm_outline_ls.points = o3d.utility.Vector3dVector([anchor, anchor + np.array([0.01, 0.0, 0.0])])
    ipm_outline_ls.lines = o3d.utility.Vector2iVector([[0, 1]])
    ipm_outline_ls.paint_uniform_color([0.35, 1.0, 0.45])


class _GroundSurfaceLookup:
    """Fast O(1) 2D coarse lookup of local LiDAR RANSAC+CSF ground elevation across ENU bounds."""

    def __init__(
        self,
        pts_xy: np.ndarray,
        pts_z: np.ndarray,
        e_min: float,
        e_max: float,
        n_min: float,
        n_max: float,
        coarse_res: float = 0.5,
    ) -> None:
        from scipy.ndimage import distance_transform_edt  # type: ignore

        self.e_min = float(e_min)
        self.n_max = float(n_max)
        self.c_res = max(float(coarse_res), 0.25)
        self.ch = max(1, int(math.ceil((n_max - n_min) / self.c_res)) + 1)
        self.cw = max(1, int(math.ceil((e_max - e_min) / self.c_res)) + 1)

        if len(pts_xy) == 0:
            self.z_grid = np.zeros((self.ch, self.cw), dtype=np.float32)
            return

        cc = np.clip(np.rint((pts_xy[:, 0] - self.e_min) / self.c_res).astype(np.int64), 0, self.cw - 1)
        rr = np.clip(np.rint((self.n_max - pts_xy[:, 1]) / self.c_res).astype(np.int64), 0, self.ch - 1)
        flat = rr * self.cw + cc
        z_sum = np.zeros(self.ch * self.cw, dtype=np.float64)
        z_cnt = np.zeros(self.ch * self.cw, dtype=np.int32)
        np.add.at(z_sum, flat, pts_z.astype(np.float64))
        np.add.at(z_cnt, flat, 1)

        valid = z_cnt > 0
        grid = np.zeros((self.ch, self.cw), dtype=np.float32)
        if np.any(valid):
            z_mean = np.zeros_like(z_sum)
            z_mean[valid] = z_sum[valid] / z_cnt[valid]
            grid = z_mean.reshape(self.ch, self.cw).astype(np.float32)
            empty = ~valid.reshape(self.ch, self.cw)
            if np.any(empty):
                _, idx = distance_transform_edt(empty, return_indices=True)
                grid = grid[idx[0], idx[1]]
        self.z_grid = grid

    def lookup(self, east: np.ndarray, north: np.ndarray) -> np.ndarray:
        cc = np.clip(np.rint((east - self.e_min) / self.c_res).astype(np.int64), 0, self.cw - 1)
        rr = np.clip(np.rint((self.n_max - north) / self.c_res).astype(np.int64), 0, self.ch - 1)
        return self.z_grid[rr, cc].astype(np.float64)


class _BaseIPMOverlay:
    """Shared CSF+RANSAC ground intersection, 3D green sheet/contour draping, and 2D path/BEV renderer."""

    def __init__(
        self,
        e_min: float,
        e_max: float,
        n_min: float,
        n_max: float,
        resolution: float,
        n_rows: int,
        n_cols: int,
        pcd_xyz: np.ndarray,
        poses_xyz: np.ndarray,
        blue_colors: np.ndarray,
        *,
        poses_ts: np.ndarray | None = None,
        pcd_labels: np.ndarray | None = None,
        is_ground: np.ndarray | None = None,
        z_ground_ref: np.ndarray | None = None,
        ground_z_min: float = -0.5,
        ground_z_max: float = 0.12,
        flat_z: bool = False,
        enable_3d_overlay: bool = True,
        max_disp_dim: int = 720,
    ) -> None:
        self.e_min = float(e_min)
        self.n_max = float(n_max)
        self.resolution = float(resolution)
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.pcd_xyz = pcd_xyz
        self.poses_xyz = poses_xyz
        self.poses_ts = poses_ts
        self.blue_colors = blue_colors
        self.colors_buf = blue_colors.copy()
        self.pt_is_green = np.zeros(len(pcd_xyz), dtype=bool)
        self.last_mask_res: tuple[np.ndarray, int, int, int, int] | None = None
        self.enable_3d_overlay = bool(enable_3d_overlay)

        p_cols = np.rint((pcd_xyz[:, 0] - self.e_min) / self.resolution).astype(np.int64)
        p_rows = np.rint((self.n_max - pcd_xyz[:, 1]) / self.resolution).astype(np.int64)
        in_grid = (p_rows >= 0) & (p_rows < self.n_rows) & (p_cols >= 0) & (p_cols < self.n_cols)

        if self.enable_3d_overlay:
            if is_ground is not None and len(is_ground) == len(pcd_xyz):
                self.pt_eligible = is_ground & in_grid
            else:
                from scipy.spatial import cKDTree  # type: ignore

                traj_xy_tree = cKDTree(poses_xyz[:, :2])
                _, nearest_t = traj_xy_tree.query(pcd_xyz[:, :2], k=1)
                z_rel = pcd_xyz[:, 2] - poses_xyz[nearest_t, 2]
                self.pt_eligible = (z_rel >= ground_z_min) & (z_rel <= ground_z_max) & in_grid
        else:
            self.pt_eligible = np.zeros(len(pcd_xyz), dtype=bool)

        self.elig_idx = np.flatnonzero(self.pt_eligible)
        self.elig_rows = p_rows[self.elig_idx]
        self.elig_cols = p_cols[self.elig_idx]

        # Precompute fast 2D elevation surface for 3D green sheet/contour draping
        if not self.enable_3d_overlay or flat_z:
            self.z_surface = _GroundSurfaceLookup(
                poses_xyz[:, :2], poses_xyz[:, 2], e_min, e_max, n_min, n_max, coarse_res=0.5
            )
        elif is_ground is not None and z_ground_ref is not None and np.any(is_ground):
            self.z_surface = _GroundSurfaceLookup(
                pcd_xyz[is_ground, :2],
                z_ground_ref[is_ground],
                e_min,
                e_max,
                n_min,
                n_max,
                coarse_res=0.5,
            )
        else:
            self.z_surface = _GroundSurfaceLookup(
                poses_xyz[:, :2], poses_xyz[:, 2], e_min, e_max, n_min, n_max, coarse_res=0.5
            )

        self.bg_bgr, self.bg_r0, self.bg_r1, self.bg_c0, self.bg_c1 = _render_blue_lidar_topdown_bg(
            pcd_xyz, self.e_min, self.n_max, self.resolution, self.n_rows, self.n_cols
        )
        if pcd_labels is not None and len(pcd_labels) == len(pcd_xyz):
            lbl_g = (pcd_labels > 0) & in_grid
            if np.any(lbl_g):
                gr = p_rows[lbl_g] - self.bg_r0
                gc = p_cols[lbl_g] - self.bg_c0
                bh, bw = self.bg_bgr.shape[:2]
                ok_bg = (gr >= 0) & (gr < bh) & (gc >= 0) & (gc < bw)
                if np.any(ok_bg):
                    self.bg_bgr[gr[ok_bg], gc[ok_bg]] = np.array(LIGHT_GREEN_BGR, dtype=np.uint8)

        bh, bw = self.bg_bgr.shape[:2]
        self.disp_scale = min(3.0, float(max_disp_dim) / max(1, max(bh, bw)))
        self.disp_w = max(1, int(round(bw * self.disp_scale)))
        self.disp_h = max(1, int(round(bh * self.disp_scale)))
        if abs(self.disp_scale - 1.0) > 1e-3:
            interp = cv2.INTER_AREA if self.disp_scale < 1.0 else cv2.INTER_NEAREST
            self.disp_bg = cv2.resize(self.bg_bgr, (self.disp_w, self.disp_h), interpolation=interp)
        else:
            self.disp_bg = self.bg_bgr.copy()

        self.disp_path_pts = np.empty((len(poses_xyz), 2), dtype=np.int32)
        if len(poses_xyz) > 0:
            px_c = ((poses_xyz[:, 0] - self.e_min) / self.resolution - self.bg_c0) * self.disp_scale
            px_r = ((self.n_max - poses_xyz[:, 1]) / self.resolution - self.bg_r0) * self.disp_scale
            self.disp_path_pts[:, 0] = np.rint(px_c).astype(np.int32)
            self.disp_path_pts[:, 1] = np.rint(px_r).astype(np.int32)

        self.disp_map_bgr = self._compose_disp_map(None)
        self._cached_disp_mask_id: tuple[int, int, int, int, int] | None = None
        self._disp_dirty = True

    def reset_colors(self) -> None:
        self.colors_buf[...] = self.blue_colors
        self.pt_is_green.fill(False)

    def apply_mask_to_scene(
        self,
        res: tuple[np.ndarray, int, int, int, int] | None,
        pcd: o3d.geometry.PointCloud,
        ipm_sheet_pcd: o3d.geometry.PointCloud,
        ipm_outline_ls: o3d.geometry.LineSet,
        show_overlay_geom: bool,
        *,
        full_recolor: bool = False,
    ) -> tuple[np.ndarray, int, int, int, int] | None:
        """Intersect CSF+RANSAC ground points with road mask, color green/blue, and update 3D sheet."""
        self.last_mask_res = res
        self._disp_dirty = True
        if res is None:
            if full_recolor or np.any(self.pt_is_green):
                self.reset_colors()
                pcd.colors = o3d.utility.Vector3dVector(self.colors_buf)
            _reset_overlay_geom(ipm_sheet_pcd, ipm_outline_ls, self.poses_xyz[0])
            return None

        road_sub, r0, r1, c0, c1 = res
        in_sub = (
            (self.elig_rows >= r0)
            & (self.elig_rows < r1)
            & (self.elig_cols >= c0)
            & (self.elig_cols < c1)
        )
        colors_changed = False
        if full_recolor:
            self.reset_colors()
            colors_changed = True
            if np.any(in_sub):
                sub_idx = self.elig_idx[in_sub]
                hit_road = road_sub[self.elig_rows[in_sub] - r0, self.elig_cols[in_sub] - c0]
                if np.any(hit_road):
                    g_pts = sub_idx[hit_road]
                    self.colors_buf[g_pts] = LIGHT_GREEN_RGB
                    self.pt_is_green[g_pts] = True
        elif np.any(in_sub):
            sub_idx = self.elig_idx[in_sub]
            hit_road = road_sub[self.elig_rows[in_sub] - r0, self.elig_cols[in_sub] - c0]
            cur_green = self.pt_is_green[sub_idx]
            add_mask = hit_road & ~cur_green
            drop_mask = (~hit_road) & cur_green
            if np.any(add_mask):
                g_pts = sub_idx[add_mask]
                self.colors_buf[g_pts] = LIGHT_GREEN_RGB
                self.pt_is_green[g_pts] = True
                colors_changed = True
            if np.any(drop_mask):
                b_pts = sub_idx[drop_mask]
                self.colors_buf[b_pts] = self.blue_colors[b_pts]
                self.pt_is_green[b_pts] = False
                colors_changed = True

        if colors_changed:
            pcd.colors = o3d.utility.Vector3dVector(self.colors_buf)

        if show_overlay_geom:
            rr, cc = np.nonzero(road_sub)
            if len(rr) > 0:
                if len(rr) > 350_000:
                    stride = max(2, int(math.ceil(len(rr) / 350_000)))
                    rr_s = rr[::stride]
                    cc_s = cc[::stride]
                else:
                    rr_s, cc_s = rr, cc
                we = self.e_min + (cc_s + c0) * self.resolution
                wn = self.n_max - (rr_s + r0) * self.resolution
                zg = self.z_surface.lookup(we, wn) - 0.025
                sheet_pts = np.column_stack((we, wn, zg))
                ipm_sheet_pcd.points = o3d.utility.Vector3dVector(sheet_pts)
                ipm_sheet_pcd.colors = o3d.utility.Vector3dVector(np.tile([0.14, 0.52, 0.22], (len(sheet_pts), 1)))
            else:
                ipm_sheet_pcd.points = o3d.utility.Vector3dVector([self.poses_xyz[0] - [0, 0, 0.025]])
                ipm_sheet_pcd.colors = o3d.utility.Vector3dVector([[0.14, 0.52, 0.22]])

            contours, _ = cv2.findContours(road_sub.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            line_pts: list[np.ndarray] = []
            line_segs: list[np.ndarray] = []
            pt_offset = 0
            for cnt in contours:
                if len(cnt) < 3:
                    continue
                pts_rc = cnt[:, 0, :]
                ce = self.e_min + (pts_rc[:, 0] + c0) * self.resolution
                cn = self.n_max - (pts_rc[:, 1] + r0) * self.resolution
                cz = self.z_surface.lookup(ce, cn) + 0.025
                line_pts.append(np.column_stack((ce, cn, cz)))
                n_c = len(ce)
                k_arr = np.arange(pt_offset, pt_offset + n_c, dtype=np.int32)
                line_segs.append(np.column_stack((k_arr, np.roll(k_arr, -1))))
                pt_offset += n_c

            if line_segs:
                ipm_outline_ls.points = o3d.utility.Vector3dVector(np.vstack(line_pts))
                ipm_outline_ls.lines = o3d.utility.Vector2iVector(np.vstack(line_segs))
                ipm_outline_ls.paint_uniform_color([0.35, 1.0, 0.45])
            else:
                ipm_outline_ls.points = o3d.utility.Vector3dVector([self.poses_xyz[0], self.poses_xyz[0] + [0.01, 0, 0]])
                ipm_outline_ls.lines = o3d.utility.Vector2iVector([[0, 1]])
                ipm_outline_ls.paint_uniform_color([0.35, 1.0, 0.45])
        else:
            _reset_overlay_geom(ipm_sheet_pcd, ipm_outline_ls, self.poses_xyz[0])

        return res

    def _compose_disp_map(
        self, mask_result: tuple[np.ndarray, int, int, int, int] | None
    ) -> np.ndarray:
        """Render pre-scaled blue LiDAR + green road mask + faint full trajectory reference."""
        canvas = self.disp_bg.copy()
        if mask_result is not None:
            road_sub, r0, r1, c0, c1 = mask_result
            ir0 = max(r0, self.bg_r0)
            ir1 = min(r1, self.bg_r1)
            ic0 = max(c0, self.bg_c0)
            ic1 = min(c1, self.bg_c1)
            if ir1 > ir0 and ic1 > ic0:
                sub_mask = road_sub[ir0 - r0 : ir1 - r0, ic0 - c0 : ic1 - c0]
                if np.any(sub_mask):
                    dr0 = max(0, int(math.floor((ir0 - self.bg_r0) * self.disp_scale)))
                    dr1 = min(self.disp_h, int(math.ceil((ir1 - self.bg_r0) * self.disp_scale)))
                    dc0 = max(0, int(math.floor((ic0 - self.bg_c0) * self.disp_scale)))
                    dc1 = min(self.disp_w, int(math.ceil((ic1 - self.bg_c0) * self.disp_scale)))
                    if dr1 > dr0 and dc1 > dc0:
                        sub_d = cv2.resize(
                            sub_mask.astype(np.uint8) * 255,
                            (dc1 - dc0, dr1 - dr0),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        sb = sub_d > 127
                        view = canvas[dr0:dr1, dc0:dc1]
                        if np.any(sb):
                            fill = np.array(LIGHT_GREEN_BGR, dtype=np.float32)
                            view[sb] = np.clip(0.45 * view[sb].astype(np.float32) + 0.55 * fill, 0, 255).astype(
                                np.uint8
                            )
                        road_full_u8 = np.zeros((self.disp_h, self.disp_w), dtype=np.uint8)
                        road_full_u8[dr0:dr1, dc0:dc1] = sub_d
                        contours, _ = cv2.findContours(road_full_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(canvas, contours, -1, (140, 255, 160), 1, cv2.LINE_AA)

        if len(self.disp_path_pts) > 1:
            cv2.polylines(canvas, [self.disp_path_pts], False, (85, 85, 65), 1, cv2.LINE_AA)
        return canvas

    def sync_to_time(self, _sim_t: float) -> bool:
        return False

    def render_2d_overlay(
        self,
        mask_result: tuple[np.ndarray, int, int, int, int] | None,
        cur_pos: np.ndarray,
        cur_yaw: float,
        sim_t: float,
        t0: float,
        max_dim: int = 720,
        *,
        refresh_road: bool = False,
    ) -> np.ndarray:
        """Render cached top-down LiDAR/road map with the live growing path created up to sim_t."""
        if refresh_road or self._disp_dirty or self._cached_disp_mask_id is None:
            self.disp_map_bgr = self._compose_disp_map(mask_result)
            self._cached_disp_mask_id = (0, 0, 0, 0, 1) if mask_result is None else (1, *mask_result[1:])
            self._disp_dirty = False

        canvas = self.disp_map_bgr.copy()
        gc = int(round(((cur_pos[0] - self.e_min) / self.resolution - self.bg_c0) * self.disp_scale))
        gr = int(round(((self.n_max - cur_pos[1]) / self.resolution - self.bg_r0) * self.disp_scale))

        if len(self.disp_path_pts) > 0:
            if self.poses_ts is not None and len(self.poses_ts) == len(self.disp_path_pts):
                cur_idx = int(np.clip(np.searchsorted(self.poses_ts, sim_t, side="right"), 1, len(self.disp_path_pts)))
            else:
                cur_idx = len(self.disp_path_pts)
            trail = np.vstack((self.disp_path_pts[:cur_idx], np.array([[gc, gr]], dtype=np.int32)))
            cv2.polylines(canvas, [trail], False, (0, 220, 255), 2, cv2.LINE_AA)
            sx, sy = int(self.disp_path_pts[0, 0]), int(self.disp_path_pts[0, 1])
            if 0 <= sx < self.disp_w and 0 <= sy < self.disp_h:
                cv2.circle(canvas, (sx, sy), 4, (255, 220, 80), -1)

        if 0 <= gc < self.disp_w and 0 <= gr < self.disp_h:
            arrow_len = max(10.0, 1.8 / self.resolution * self.disp_scale)
            tip_c = int(round(gc + math.cos(cur_yaw) * arrow_len))
            tip_r = int(round(gr - math.sin(cur_yaw) * arrow_len))
            cv2.circle(canvas, (gc, gr), 5, (0, 140, 255), -1)
            cv2.arrowedLine(canvas, (gc, gr), (tip_c, tip_r), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

        if max_dim < max(self.disp_w, self.disp_h):
            s = float(max_dim) / float(max(self.disp_w, self.disp_h))
            canvas = cv2.resize(
                canvas,
                (max(1, int(round(self.disp_w * s))), max(1, int(round(self.disp_h * s)))),
                interpolation=cv2.INTER_AREA,
            )

        cv2.rectangle(canvas, (6, 6), (min(canvas.shape[1] - 6, 400), 34), (15, 15, 15), -1)
        cv2.putText(
            canvas,
            f"Top-Down Path & Road Map | t={sim_t - t0:.2f}s",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (130, 255, 150),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def render_highres_path_map(
        self,
        mask_result: tuple[np.ndarray, int, int, int, int] | None,
        sim_t: float,
        t0: float,
        *,
        max_dim: int = 2400,
    ) -> np.ndarray:
        """Render full/high-resolution top-down LiDAR + green road + driven path image for disk export."""
        canvas = self.bg_bgr.copy()
        ch, cw = canvas.shape[:2]
        if mask_result is not None:
            road_sub, r0, r1, c0, c1 = mask_result
            ir0, ir1 = max(r0, self.bg_r0), min(r1, self.bg_r1)
            ic0, ic1 = max(c0, self.bg_c0), min(c1, self.bg_c1)
            if ir1 > ir0 and ic1 > ic0:
                sub_mask = road_sub[ir0 - r0 : ir1 - r0, ic0 - c0 : ic1 - c0]
                view = canvas[ir0 - self.bg_r0 : ir1 - self.bg_r0, ic0 - self.bg_c0 : ic1 - self.bg_c0]
                if np.any(sub_mask):
                    fill = np.array(LIGHT_GREEN_BGR, dtype=np.float32)
                    view[sub_mask] = np.clip(0.45 * view[sub_mask].astype(np.float32) + 0.55 * fill, 0, 255).astype(
                        np.uint8
                    )
        if max(ch, cw) > max_dim:
            scale = float(max_dim) / float(max(ch, cw))
            canvas = cv2.resize(
                canvas, (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), interpolation=cv2.INTER_AREA
            )
        else:
            scale = 1.0

        if len(self.poses_xyz) > 0:
            if self.poses_ts is not None and len(self.poses_ts) == len(self.poses_xyz):
                cur_idx = int(np.clip(np.searchsorted(self.poses_ts, sim_t, side="right"), 1, len(self.poses_xyz)))
            else:
                cur_idx = len(self.poses_xyz)
            pts_px = np.column_stack(
                (
                    np.rint(((self.poses_xyz[:, 0] - self.e_min) / self.resolution - self.bg_c0) * scale),
                    np.rint(((self.n_max - self.poses_xyz[:, 1]) / self.resolution - self.bg_r0) * scale),
                )
            ).astype(np.int32)
            if len(pts_px) > 1:
                cv2.polylines(canvas, [pts_px], False, (85, 85, 65), 1, cv2.LINE_AA)
            cv2.polylines(canvas, [pts_px[:cur_idx]], False, (0, 220, 255), max(2, int(round(2.5 * scale))), cv2.LINE_AA)
            cv2.circle(canvas, (int(pts_px[0, 0]), int(pts_px[0, 1])), 6, (255, 220, 80), -1)
            cv2.circle(canvas, (int(pts_px[cur_idx - 1, 0]), int(pts_px[cur_idx - 1, 1])), 6, (0, 140, 255), -1)
        return canvas


class _PathTopdownOverlay(_BaseIPMOverlay):
    """Top-down LiDAR + driven path tracker used when live masks and --ipm-map are omitted."""

    def __init__(
        self,
        pcd_xyz: np.ndarray,
        poses_xyz: np.ndarray,
        poses_ts: np.ndarray,
        blue_colors: np.ndarray,
        *,
        resolution: float = 0.12,
        pcd_labels: np.ndarray | None = None,
    ) -> None:
        pad = 6.0
        e_min = float(min(poses_xyz[:, 0].min(), pcd_xyz[:, 0].min()) - pad)
        e_max = float(max(poses_xyz[:, 0].max(), pcd_xyz[:, 0].max()) + pad)
        n_min = float(min(poses_xyz[:, 1].min(), pcd_xyz[:, 1].min()) - pad)
        n_max = float(max(poses_xyz[:, 1].max(), pcd_xyz[:, 1].max()) + pad)
        res = max(float(resolution), 0.10)
        n_rows = max(1, int(math.ceil((n_max - n_min) / res)))
        n_cols = max(1, int(math.ceil((e_max - e_min) / res)))
        super().__init__(
            e_min,
            e_max,
            n_min,
            n_max,
            res,
            n_rows,
            n_cols,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=poses_ts,
            pcd_labels=pcd_labels,
            enable_3d_overlay=False,
        )
        print(f"[PathMap] Ready: {self.disp_w}x{self.disp_h} top-down view @ {res:.2f} m/px")

    def update_3d_scene(
        self,
        _pcd: o3d.geometry.PointCloud,
        _ipm_sheet_pcd: o3d.geometry.PointCloud,
        _ipm_outline_ls: o3d.geometry.LineSet,
        _show_overlay_geom: bool,
    ) -> None:
        return None


class _SegmentedPCDProgressOverlay(_BaseIPMOverlay):
    """Sequentially highlights pre-segmented green ground points (`labels > 0`) as the gocart moves forward."""

    def __init__(
        self,
        pcd_xyz: np.ndarray,
        pcd_labels: np.ndarray,
        poses_xyz: np.ndarray,
        poses_yaws: np.ndarray,
        poses_ts: np.ndarray,
        blue_colors: np.ndarray,
        *,
        resolution: float = 0.12,
        reveal_ahead: float = 13.5,
        reveal_behind: float = 2.5,
        reveal_lat: float = 12.5,
        flat_z: bool = False,
    ) -> None:
        from scipy.spatial import cKDTree  # type: ignore

        pad = max(6.0, float(reveal_ahead) + 2.0)
        e_min = float(min(poses_xyz[:, 0].min(), pcd_xyz[:, 0].min()) - pad)
        e_max = float(max(poses_xyz[:, 0].max(), pcd_xyz[:, 0].max()) + pad)
        n_min = float(min(poses_xyz[:, 1].min(), pcd_xyz[:, 1].min()) - pad)
        n_max = float(max(poses_xyz[:, 1].max(), pcd_xyz[:, 1].max()) + pad)
        res = max(float(resolution), 0.10)
        n_rows = max(1, int(math.ceil((n_max - n_min) / res)))
        n_cols = max(1, int(math.ceil((e_max - e_min) / res)))

        seg_mask = (pcd_labels > 0).astype(bool)
        super().__init__(
            e_min,
            e_max,
            n_min,
            n_max,
            res,
            n_rows,
            n_cols,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=poses_ts,
            pcd_labels=None,
            is_ground=seg_mask,
            z_ground_ref=pcd_xyz[:, 2],
            flat_z=flat_z,
            enable_3d_overlay=True,
        )

        self.seg_idx = np.flatnonzero(seg_mask)
        self.road_grid = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        self.target_lit = 0
        self.applied_lit = -1
        self._did_rewind = False

        if len(self.seg_idx) == 0 or len(poses_xyz) == 0:
            self.seg_sorted_idx = np.zeros(0, dtype=np.int64)
            self.seg_sorted_t = np.zeros(0, dtype=np.float64)
            self.seg_sorted_rows = np.zeros(0, dtype=np.int64)
            self.seg_sorted_cols = np.zeros(0, dtype=np.int64)
            return

        # Pick compact trajectory steps (~0.40 m or ~4 deg apart) so association runs in milliseconds
        step_indices: list[int] = [0]
        last_xy = poses_xyz[0, :2]
        last_yaw = float(poses_yaws[0])
        for i in range(1, len(poses_xyz) - 1):
            d_m = math.hypot(float(poses_xyz[i, 0] - last_xy[0]), float(poses_xyz[i, 1] - last_xy[1]))
            d_y = abs(math.atan2(math.sin(float(poses_yaws[i]) - last_yaw), math.cos(float(poses_yaws[i]) - last_yaw)))
            if d_m >= 0.40 or d_y >= math.radians(4.0):
                step_indices.append(i)
                last_xy = poses_xyz[i, :2]
                last_yaw = float(poses_yaws[i])
        if step_indices[-1] != len(poses_xyz) - 1:
            step_indices.append(len(poses_xyz) - 1)

        s_idx = np.asarray(step_indices, dtype=np.int64)
        step_xy = poses_xyz[s_idx, :2]
        step_yaw = poses_yaws[s_idx]
        step_t = poses_ts[s_idx]

        seg_xy = pcd_xyz[self.seg_idx, :2]
        seg_tree = cKDTree(seg_xy)
        sentinel = len(s_idx)
        first_step = np.full(len(self.seg_idx), sentinel, dtype=np.int32)
        r_search = math.hypot(max(float(reveal_ahead), float(reveal_behind)), float(reveal_lat))

        for k in range(len(s_idx)):
            cand_raw = seg_tree.query_ball_point(step_xy[k], r_search)
            if not cand_raw:
                continue
            cand = np.asarray(cand_raw, dtype=np.int64)
            cand = cand[first_step[cand] == sentinel]
            if len(cand) == 0:
                continue
            dx = seg_xy[cand, 0] - step_xy[k, 0]
            dy = seg_xy[cand, 1] - step_xy[k, 1]
            cy, sy = math.cos(float(step_yaw[k])), math.sin(float(step_yaw[k]))
            f_loc = cy * dx + sy * dy
            l_loc = -sy * dx + cy * dy
            hit = (f_loc >= -float(reveal_behind)) & (f_loc <= float(reveal_ahead)) & (np.abs(l_loc) <= float(reveal_lat))
            if np.any(hit):
                first_step[cand[hit]] = k

        unassigned = first_step == sentinel
        if np.any(unassigned):
            _, nearest_k = cKDTree(step_xy).query(seg_xy[unassigned], k=1)
            first_step[unassigned] = nearest_k.astype(np.int32)

        reveal_t = step_t[first_step]
        order = np.argsort(reveal_t, kind="mergesort")
        self.seg_sorted_idx = self.seg_idx[order]
        self.seg_sorted_t = reveal_t[order]
        p_cols = np.clip(np.rint((pcd_xyz[self.seg_sorted_idx, 0] - self.e_min) / self.resolution).astype(np.int64), 0, self.n_cols - 1)
        p_rows = np.clip(np.rint((self.n_max - pcd_xyz[self.seg_sorted_idx, 1]) / self.resolution).astype(np.int64), 0, self.n_rows - 1)
        self.seg_sorted_rows = p_rows
        self.seg_sorted_cols = p_cols
        print(
            f"[PreSegmented] Indexed {len(self.seg_idx):,} pre-segmented green ground pts "
            f"across {len(s_idx):,} poses @ {self.resolution:.2f} m/px (0s CSF+RANSAC)."
        )

    def sync_to_time(self, sim_t: float) -> bool:
        if len(self.seg_sorted_t) == 0:
            return False
        new_lit = int(np.searchsorted(self.seg_sorted_t, sim_t, side="right"))
        if new_lit == self.target_lit and self.applied_lit == new_lit:
            return False
        if new_lit < self.target_lit:
            self._did_rewind = True
        self.target_lit = new_lit
        return True

    def update_3d_scene(
        self,
        pcd: o3d.geometry.PointCloud,
        ipm_sheet_pcd: o3d.geometry.PointCloud,
        ipm_outline_ls: o3d.geometry.LineSet,
        show_overlay_geom: bool,
    ) -> tuple[np.ndarray, int, int, int, int] | None:
        new_lit = int(self.target_lit)
        old_lit = int(self.applied_lit)

        if old_lit < 0:
            self.reset_colors()
            self.road_grid.fill(False)
            if new_lit > 0:
                idx = self.seg_sorted_idx[:new_lit]
                self.colors_buf[idx] = LIGHT_GREEN_RGB
                self.pt_is_green[idx] = True
                self.road_grid[self.seg_sorted_rows[:new_lit], self.seg_sorted_cols[:new_lit]] = True
            pcd.colors = o3d.utility.Vector3dVector(self.colors_buf)
        elif new_lit > old_lit:
            delta = self.seg_sorted_idx[old_lit:new_lit]
            self.colors_buf[delta] = LIGHT_GREEN_RGB
            self.pt_is_green[delta] = True
            self.road_grid[self.seg_sorted_rows[old_lit:new_lit], self.seg_sorted_cols[old_lit:new_lit]] = True
            pcd.colors = o3d.utility.Vector3dVector(self.colors_buf)
        elif new_lit < old_lit:
            delta = self.seg_sorted_idx[new_lit:old_lit]
            self.colors_buf[delta] = self.blue_colors[delta]
            self.pt_is_green[delta] = False
            self.road_grid.fill(False)
            if new_lit > 0:
                self.road_grid[self.seg_sorted_rows[:new_lit], self.seg_sorted_cols[:new_lit]] = True
            pcd.colors = o3d.utility.Vector3dVector(self.colors_buf)

        self.applied_lit = new_lit
        self._did_rewind = False

        if new_lit > 0:
            sub_mask = self.road_grid[self.bg_r0 : self.bg_r1, self.bg_c0 : self.bg_c1]
            self.last_mask_res = (sub_mask, self.bg_r0, self.bg_r1, self.bg_c0, self.bg_c1)
        else:
            self.last_mask_res = None
        self._disp_dirty = True

        # Keep 3D sheet empty/uncluttered so the actual pre-segmented green points shine directly
        _reset_overlay_geom(ipm_sheet_pcd, ipm_outline_ls, self.poses_xyz[0])
        if show_overlay_geom and self.last_mask_res is not None:
            sub_mask, r0, _, c0, _ = self.last_mask_res
            filled = cv2.morphologyEx(
                sub_mask.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), dtype=np.uint8),
            )
            contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            line_pts: list[np.ndarray] = []
            line_segs: list[np.ndarray] = []
            pt_offset = 0
            for cnt in contours:
                if len(cnt) < 4:
                    continue
                pts_rc = cnt[:, 0, :]
                ce = self.e_min + (pts_rc[:, 0] + c0) * self.resolution
                cn = self.n_max - (pts_rc[:, 1] + r0) * self.resolution
                cz = self.z_surface.lookup(ce, cn) + 0.03
                line_pts.append(np.column_stack((ce, cn, cz)))
                n_c = len(ce)
                k_arr = np.arange(pt_offset, pt_offset + n_c, dtype=np.int32)
                line_segs.append(np.column_stack((k_arr, np.roll(k_arr, -1))))
                pt_offset += n_c
            if line_segs:
                ipm_outline_ls.points = o3d.utility.Vector3dVector(np.vstack(line_pts))
                ipm_outline_ls.lines = o3d.utility.Vector2iVector(np.vstack(line_segs))
                ipm_outline_ls.paint_uniform_color([0.35, 1.0, 0.45])

        return self.last_mask_res


class _StaticIPMOverlay(_BaseIPMOverlay):
    """Overlays a prebuilt green IPM road map on CSF+RANSAC LiDAR ground points during playback."""

    def __init__(
        self,
        ipm_map_path: Path,
        ipm_meta_path: Path,
        pcd_xyz: np.ndarray,
        poses_xyz: np.ndarray,
        blue_colors: np.ndarray,
        *,
        poses_ts: np.ndarray | None = None,
        road_alpha_threshold: float = 0.5,
        is_ground: np.ndarray | None = None,
        z_ground_ref: np.ndarray | None = None,
        ground_z_min: float = -0.5,
        ground_z_max: float = 0.12,
        flat_z: bool = False,
    ) -> None:
        ipm_bgr, ipm_grid = load_ipm_raster_and_grid(ipm_map_path, ipm_meta_path)
        drivable = extract_drivable_mask_from_ipm(ipm_bgr, road_alpha_threshold=road_alpha_threshold)
        res = float(ipm_grid.resolution_m_per_px)
        e_min = float(ipm_grid.east_min_m)
        n_max = float(ipm_grid.north_max_m)
        e_max = e_min + ipm_grid.width_px * res
        n_min = n_max - ipm_grid.height_px * res
        super().__init__(
            e_min,
            e_max,
            n_min,
            n_max,
            res,
            ipm_grid.height_px,
            ipm_grid.width_px,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=poses_ts,
            is_ground=is_ground,
            z_ground_ref=z_ground_ref,
            ground_z_min=ground_z_min,
            ground_z_max=ground_z_max,
            flat_z=flat_z,
        )
        self.static_res = (drivable, 0, self.n_rows, 0, self.n_cols)
        self.last_mask_res = self.static_res
        self._did_init = False
        print(
            f"[StaticIPM] Loaded {ipm_map_path.name} ({self.n_cols}x{self.n_rows} @ {res:.2f} m/px) | "
            f"eligible CSF+RANSAC ground pts={len(self.elig_idx):,}"
        )

    def update_3d_scene(
        self,
        pcd: o3d.geometry.PointCloud,
        ipm_sheet_pcd: o3d.geometry.PointCloud,
        ipm_outline_ls: o3d.geometry.LineSet,
        show_overlay_geom: bool,
    ) -> tuple[np.ndarray, int, int, int, int] | None:
        out = self.apply_mask_to_scene(
            self.static_res, pcd, ipm_sheet_pcd, ipm_outline_ls, show_overlay_geom, full_recolor=not self._did_init
        )
        self._did_init = True
        return out


class _LiveIPMSimulator(_BaseIPMOverlay):
    """Incrementally ray-casts camera masks onto LiDAR normal planes and intersects with CSF+RANSAC ground."""

    def __init__(
        self,
        cameras: list,
        traj: FusedTrajectory,
        pcd_xyz: np.ndarray,
        poses_xyz: np.ndarray,
        blue_colors: np.ndarray,
        *,
        poses_ts: np.ndarray | None = None,
        resolution: float,
        fwd_min: float,
        fwd_max: float,
        lat: float,
        prob_threshold: float,
        min_mask_frac: float,
        close_m: float,
        bridge_unseen_m: float = 1.6,
        max_gsd_m: float,
        ground_z_min: float,
        ground_z_max: float,
        use_dyn_attitude: bool,
        lidar_dir: Path | None = None,
        rig: SensorRig | None = None,
        use_lidar_normal_plane: bool = True,
        max_frames: int | None = None,
        is_ground: np.ndarray | None = None,
        z_ground_ref: np.ndarray | None = None,
        flat_z: bool = False,
    ) -> None:
        self.cameras = cameras
        self.traj = traj
        self.fwd_min = float(fwd_min)
        self.fwd_max = float(fwd_max)
        self.lat = float(lat)
        self.prob_threshold = float(prob_threshold)
        self.close_m = float(close_m)
        self.bridge_unseen_m = float(bridge_unseen_m)
        self.max_gsd_m = float(max_gsd_m)
        self.use_dyn_attitude = bool(use_dyn_attitude)

        e_min = float(min(traj.east.min(), pcd_xyz[:, 0].min()) - (fwd_max + 5.0))
        e_max = float(max(traj.east.max(), pcd_xyz[:, 0].max()) + (fwd_max + 5.0))
        n_min = float(min(traj.north.min(), pcd_xyz[:, 1].min()) - (fwd_max + 5.0))
        n_max = float(max(traj.north.max(), pcd_xyz[:, 1].max()) + (fwd_max + 5.0))
        self.acc = IPMGridAccumulator(e_min, e_max, n_min, n_max, float(resolution))

        super().__init__(
            self.acc.e_min,
            e_max,
            n_min,
            self.acc.n_max,
            self.acc.resolution,
            self.acc.n_rows,
            self.acc.n_cols,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=poses_ts,
            is_ground=is_ground,
            z_ground_ref=z_ground_ref,
            ground_z_min=ground_z_min,
            ground_z_max=ground_z_max,
            flat_z=flat_z,
        )

        # Collect sorted mask events within GPS/IMU coverage & chassis silhouettes
        t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
        t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
        events: list[tuple[float, int, Path]] = []
        valid_ts: list[float] = []
        self.cam_valid_masks: list[np.ndarray | None] = []
        for cam_i, cam in enumerate(cameras):
            mfiles = list_mask_files(cam.mask_dir, max_frames=max_frames)
            cm = detect_chassis_occlusion_mask(
                mfiles, cam.config.width, cam.config.height, sample_count=80, edge_dilate_px=8
            )
            self.cam_valid_masks.append(cm.astype(np.float32) if cm is not None else None)
            for mpath in mfiles:
                t = parse_timestamp_s(mpath)
                if t_start <= t <= t_end:
                    events.append((t, cam_i, mpath))
                    valid_ts.append(t)
        events.sort(key=lambda x: x[0])
        self.events = events
        prev_cam_poses: list[tuple[float, float, float, float, float] | None] = [None] * len(cameras)
        self.event_weights: list[float] = []
        self.event_rois: list[tuple[int, int, int, int]] = []
        for t, cam_i, _ in events:
            pose = traj.pose_at(t)
            self.event_weights.append(compute_motion_frame_weight(pose, prev_cam_poses[cam_i]))
            prev_cam_poses[cam_i] = pose
            self.event_rois.append(self._compute_event_roi(pose, cameras[cam_i].config))

        self.plane_lookup = (
            _build_lidar_ground_plane_lookup(valid_ts, rig, lidar_dir)
            if use_lidar_normal_plane and rig is not None and lidar_dir is not None
            else None
        )
        self.cam_c_shifts = [0.0] * len(cameras)
        if self.plane_lookup is not None:
            med_a = float(np.median(self.plane_lookup[1]))
            med_b = float(np.median(self.plane_lookup[2]))
            med_c = float(np.median(self.plane_lookup[3]))
            for cam_i, cam in enumerate(cameras):
                cam_b = cam.config.extrinsics.t_base_cam
                med_h_scan = float(cam_b[2] - (med_a * cam_b[0] + med_b * cam_b[1] + med_c))
                if abs(med_h_scan - cam.config.height_above_ground) > 0.08:
                    self.cam_c_shifts[cam_i] = med_h_scan - cam.config.height_above_ground

        self.eff_fwd_min = (
            min(self.fwd_min, 0.75)
            if any(m is not None for m in self.cam_valid_masks)
            else (min(self.fwd_min, 1.0) if self.plane_lookup is not None else self.fwd_min)
        )
        self.min_mask_frac = float(min_mask_frac)
        self.applied_count = 0
        self.road_grid = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        self.obs_bounds: list[int] | None = None
        self.dirty_box: list[int] | None = None
        self.needs_full_refresh = False
        self.has_computed = False
        self.did_rewind = False

        # Compact cropped snapshots keep rewind fast without duplicating full empty grids
        self.snapshots: list[tuple[int, int, int, int, int, np.ndarray, np.ndarray]] = []
        self.snap_interval = max(40, len(self.events) // 5) if self.events else 40
        print(
            f"[LiveIPM] Ready: {len(self.events)} mask events across {len(cameras)} camera(s) @ {self.resolution:.2f} m/px | "
            f"eligible CSF+RANSAC ground pts={len(self.elig_idx):,}"
        )

    def _compute_event_roi(self, pose: tuple[float, float, float, float, float], cfg) -> tuple[int, int, int, int]:
        from ipm_pipeline.ipm import camera_enu_position

        cam_e, cam_n = camera_enu_position(pose[0], pose[1], pose[2], cfg)
        cam_world_yaw = pose[2] + cfg.extrinsics.horizontal_yaw_in_base()
        cy_c, sy_c = math.cos(cam_world_yaw), math.sin(cam_world_yaw)
        corners_f = np.array([0.0, 0.0, self.fwd_max, self.fwd_max], dtype=np.float64)
        corners_l = np.array([-self.lat, self.lat, -self.lat, self.lat], dtype=np.float64)
        ce = cam_e + cy_c * corners_f - sy_c * corners_l
        cn = cam_n + sy_c * corners_f + cy_c * corners_l
        c0 = max(0, int(math.floor((float(ce.min()) - self.e_min) / self.resolution)))
        c1 = min(self.n_cols, int(math.ceil((float(ce.max()) - self.e_min) / self.resolution)) + 1)
        r0 = max(0, int(math.floor((self.n_max - float(cn.max())) / self.resolution)))
        r1 = min(self.n_rows, int(math.ceil((self.n_max - float(cn.min())) / self.resolution)) + 1)
        return r0, r1, c0, c1

    def _mark_dirty(self, roi: tuple[int, int, int, int]) -> None:
        r0, r1, c0, c1 = roi
        if r1 <= r0 or c1 <= c0:
            return
        if self.obs_bounds is None:
            self.obs_bounds = [r0, r1, c0, c1]
        else:
            self.obs_bounds[0] = min(self.obs_bounds[0], r0)
            self.obs_bounds[1] = max(self.obs_bounds[1], r1)
            self.obs_bounds[2] = min(self.obs_bounds[2], c0)
            self.obs_bounds[3] = max(self.obs_bounds[3], c1)
        if self.dirty_box is None:
            self.dirty_box = [r0, r1, c0, c1]
        else:
            self.dirty_box[0] = min(self.dirty_box[0], r0)
            self.dirty_box[1] = max(self.dirty_box[1], r1)
            self.dirty_box[2] = min(self.dirty_box[2], c0)
            self.dirty_box[3] = max(self.dirty_box[3], c1)

    def _project_event(self, event_idx: int) -> None:
        t, cam_i, mpath = self.events[event_idx]
        cam = self.cameras[cam_i]
        cfg = cam.config
        mask = read_grayscale_mask(mpath, cfg.width, cfg.height)
        if mask is None or float((mask >= 127).mean()) < self.min_mask_frac:
            return
        pose = self.traj.pose_at(t)
        plane_abc = None
        cam_b = cfg.extrinsics.t_base_cam
        if self.plane_lookup is not None:
            tp_arr, a_arr, b_arr, c_arr = self.plane_lookup
            plane_abc = (
                float(np.interp(t, tp_arr, a_arr)),
                float(np.interp(t, tp_arr, b_arr)),
                float(np.interp(t, tp_arr, c_arr)) + self.cam_c_shifts[cam_i],
            )
        self.acc.add_observation(
            mask_u8=mask,
            pose=pose,
            cfg=cfg,
            fwd_min=self.eff_fwd_min,
            fwd_max=self.fwd_max,
            lat_half=self.lat,
            use_dyn_attitude=self.use_dyn_attitude,
            max_gsd_m=self.max_gsd_m,
            valid_mask_f32=self.cam_valid_masks[cam_i],
            ground_plane_abc=plane_abc,
            cam_in_base=cam_b,
            frame_weight=self.event_weights[event_idx],
        )
        self._mark_dirty(self.event_rois[event_idx])

    def sync_to_time(self, sim_t: float) -> bool:
        """Advance or rewind IPM accumulation to sim_t; return True if mask state changed."""
        target = 0
        while target < len(self.events) and self.events[target][0] <= sim_t:
            target += 1
        if target == self.applied_count:
            return False

        if target < self.applied_count:
            self.acc.hits.fill(0.0)
            self.acc.seen.fill(0.0)
            self.road_grid.fill(False)
            self.obs_bounds = None
            self.dirty_box = None
            self.needs_full_refresh = True
            self.has_computed = False
            self.did_rewind = True
            snap_cnt = 0
            for s_cnt, sr0, sr1, sc0, sc1, s_h, s_s in self.snapshots:
                if s_cnt <= target:
                    snap_cnt = s_cnt
                    self.acc.hits[sr0:sr1, sc0:sc1] = s_h
                    self.acc.seen[sr0:sr1, sc0:sc1] = s_s
                    self.obs_bounds = [sr0, sr1, sc0, sc1]
            self.applied_count = snap_cnt

        while self.applied_count < target:
            self._project_event(self.applied_count)
            self.applied_count += 1
            if (
                self.obs_bounds is not None
                and self.applied_count % self.snap_interval == 0
                and len(self.snapshots) < 5
                and (not self.snapshots or self.applied_count > self.snapshots[-1][0])
            ):
                sr0, sr1, sc0, sc1 = self.obs_bounds
                self.snapshots.append(
                    (
                        self.applied_count,
                        sr0,
                        sr1,
                        sc0,
                        sc1,
                        self.acc.hits[sr0:sr1, sc0:sc1].copy(),
                        self.acc.seen[sr0:sr1, sc0:sc1].copy(),
                    )
                )
        return True

    def compute_active_road_mask(self) -> tuple[np.ndarray, int, int, int, int] | None:
        """Incrementally update `self.road_grid` on dirty ROIs and return tight observed crop."""
        if self.obs_bounds is None:
            return None
        pad = max(48, int(math.ceil((max(self.close_m, self.bridge_unseen_m, 1.5) + 1.0) / self.resolution)))
        ob_r0 = max(0, self.obs_bounds[0] - pad)
        ob_r1 = min(self.n_rows, self.obs_bounds[1] + pad)
        ob_c0 = max(0, self.obs_bounds[2] - pad)
        ob_c1 = min(self.n_cols, self.obs_bounds[3] + pad)

        if self.has_computed and not self.needs_full_refresh and self.dirty_box is None:
            return self.road_grid[ob_r0:ob_r1, ob_c0:ob_c1], ob_r0, ob_r1, ob_c0, ob_c1

        seen_sub_global = self.acc.seen[ob_r0:ob_r1:4, ob_c0:ob_c1:4]
        pos_sample = seen_sub_global[seen_sub_global > 0.0]
        if len(pos_sample) == 0:
            return None
        eff_min_seen = default_min_seen_weight(pos_sample)

        if not self.has_computed or self.needs_full_refresh or self.dirty_box is None:
            upd_r0, upd_r1, upd_c0, upd_c1 = ob_r0, ob_r1, ob_c0, ob_c1
            core_r0, core_r1, core_c0, core_c1 = ob_r0, ob_r1, ob_c0, ob_c1
            self.needs_full_refresh = False
        else:
            dr0, dr1, dc0, dc1 = self.dirty_box
            upd_r0 = max(0, dr0 - pad)
            upd_r1 = min(self.n_rows, dr1 + pad)
            upd_c0 = max(0, dc0 - pad)
            upd_c1 = min(self.n_cols, dc1 + pad)
            core_pad = max(4, pad // 3)
            core_r0 = max(0, dr0 - core_pad)
            core_r1 = min(self.n_rows, dr1 + core_pad)
            core_c0 = max(0, dc0 - core_pad)
            core_c1 = min(self.n_cols, dc1 + core_pad)

        seen_patch = self.acc.seen[upd_r0:upd_r1, upd_c0:upd_c1]
        hits_patch = self.acc.hits[upd_r0:upd_r1, upd_c0:upd_c1]
        if np.any(seen_patch > 0.0):
            prob = np.divide(hits_patch, seen_patch, out=np.zeros_like(hits_patch), where=seen_patch > 0.0)
            green_bgr = stylize_green_black(
                prob,
                seen_patch,
                prob_threshold=self.prob_threshold,
                close_m=self.close_m,
                edge_sigma_px=0.0,
                padding_px=0,
                resolution_m=self.resolution,
                min_seen_weight=eff_min_seen,
                bridge_unseen_m=self.bridge_unseen_m,
            )
            patch_road = green_bgr[:, :, 1] >= 98
            self.road_grid[core_r0:core_r1, core_c0:core_c1] = patch_road[
                core_r0 - upd_r0 : core_r1 - upd_r0,
                core_c0 - upd_c0 : core_c1 - upd_c0,
            ]
        self.dirty_box = None
        self.has_computed = True
        return self.road_grid[ob_r0:ob_r1, ob_c0:ob_c1], ob_r0, ob_r1, ob_c0, ob_c1

    def update_3d_scene(
        self,
        pcd: o3d.geometry.PointCloud,
        ipm_sheet_pcd: o3d.geometry.PointCloud,
        ipm_outline_ls: o3d.geometry.LineSet,
        show_overlay_geom: bool,
    ) -> tuple[np.ndarray, int, int, int, int] | None:
        """Update 3D LiDAR point colors (blue gradient + CSF/RANSAC light-green road) and 3D IPM overlay."""
        res = self.compute_active_road_mask()
        rewound = self.did_rewind
        self.did_rewind = False
        return self.apply_mask_to_scene(
            res, pcd, ipm_sheet_pcd, ipm_outline_ls, show_overlay_geom, full_recolor=rewound
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset folder containing gps/, imu/, and optional lidar/.")
    ap.add_argument("--pcd", type=Path, default=None, help="Stitched .pcd or .ply map to display (optional; otherwise built from lidar/).")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--urdf", type=Path, default=None, help="Rover .urdf file for sensor offsets, camera extrinsics, & IMU rotation.")
    src.add_argument("--tf-dir", type=Path, default=None, help="Optional legacy tf/ folder.")
    ap.add_argument("--camera-link", default=None, help="Shared URDF camera base link name.")
    ap.add_argument("--stereo-baseline", type=float, default=0.0, help="Stereo baseline (m) between left and right cameras.")
    ap.add_argument("--base-height", type=float, default=None, help="Height of base_link above ground (m).")
    add_ipm_args(ap)
    add_csf_ransac_args(ap)
    ap.add_argument("--ipm-map", type=Path, default=None, help="Optional prebuilt green IPM road map PNG (used when live masks are omitted or --no-live-ipm).")
    ap.add_argument("--ipm-meta", type=Path, default=None, help="Metadata JSON matching --ipm-map (defaults to ipm_road_map_metadata.json beside --ipm-map).")
    ap.add_argument("--road-alpha-threshold", type=float, default=0.5, help="Green channel threshold (0..1) on --ipm-map.")
    ap.add_argument("--no-csf-ransac", action="store_true", help="Disable Inverted Cloth + Tiled RANSAC ground detection and use fixed --ground-z-min/max band.")
    ap.add_argument("--force-resegment", action="store_true", help="Force fresh CSF+RANSAC/IPM segmentation even if --pcd already contains segmented ground labels.")
    ap.add_argument("--no-progressive-ground", action="store_true", help="Show all pre-segmented green ground points at t=0 instead of sequentially highlighting forward along the path.")
    ap.add_argument("--ground-z-min", type=float, default=-0.5, help="Fallback min Z relative to track if --no-csf-ransac is set (m).")
    ap.add_argument("--ground-z-max", type=float, default=0.12, help="Fallback max Z relative to track if --no-csf-ransac is set (m).")
    ap.add_argument("--no-live-ipm", action="store_true", help="Only play camera mask windows without live 3D IPM projection.")
    ap.add_argument("--voxel-size", type=float, default=0.10, help="Display voxel downsample size in meters (0 keeps all points).")
    ap.add_argument("--stride", type=int, default=2, help="Scan stride when building map from raw lidar/ folder.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional scan limit when building map from raw lidar/ folder.")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 5.0 speeds playback up by 5x).")
    ap.add_argument("--fps", type=float, default=20.0, help="Target animation rate in frames per second.")
    ap.add_argument("--point-size", type=float, default=2.0, help="Rendered point size in pixels.")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Extra vertical offset (m) for gocart model above road surface.")
    ap.add_argument("--flat-z", action="store_true", help="Keep gocart Z flat at 0.0 (+ --z-offset) without tracking point cloud Z.")
    ap.add_argument("--use-gps-alt", action="store_true", help="Drive gocart Z from cleaned GPS altitude delta instead of point cloud ground Z.")
    ap.add_argument("--follow", action="store_true", help="Follow the gocart in 3rd-person view.")
    ap.add_argument("--loop", action="store_true", help="Loop playback continuously when reaching the end (default on for interactive playback).")
    ap.add_argument("--no-loop", action="store_true", help="Pause at the end of interactive playback instead of looping back to the start.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Ignore IMU roll/pitch tilt when orienting the gocart and IPM.")
    ap.add_argument("--mask-width", type=int, default=560, help="Display width (px) for each synchronized mask window.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional directory to save constructed topdown_path_map.png and ipm_road_map_green.png.")
    ap.add_argument("--save-topdown-map", type=Path, default=None, help="Optional PNG path to save the constructed top-down path & road map.")
    ap.add_argument("--no-topdown-map", action="store_true", help="Disable the live 2D Top-Down Path & Road Map window / video inset.")
    ap.add_argument("--save-video", type=Path, default=None, help="Optional .mp4/.avi path to record the 3D animation.")
    args = ap.parse_args()

    if args.speed <= 0.0:
        ap.error("--speed must be > 0.")

    data_dir = args.data_dir.expanduser().resolve()
    pcd_path = args.pcd.expanduser().resolve() if args.pcd else None

    has_masks = args.left_masks is not None or args.right_masks is not None or bool(args.camera)
    mask_dirs = collect_camera_mask_dirs(args) if has_masks else {}

    rig: SensorRig | None = None
    if args.urdf is not None or args.tf_dir is not None:
        rig = load_sensor_rig(
            urdf_path=args.urdf.expanduser().resolve() if args.urdf else None,
            tf_dir=args.tf_dir.expanduser().resolve() if args.tf_dir else None,
            camera_names=tuple(mask_dirs.keys()),
            camera_link=args.camera_link,
            stereo_baseline_m=args.stereo_baseline,
            base_height_m=args.base_height,
            require_lidar=(pcd_path is None),
        )

    traj = load_fused_trajectory(data_dir, rig=rig)
    ipm_map_path = args.ipm_map.expanduser().resolve() if args.ipm_map else None

    pcd, blue_colors, pcd_labels = _load_static_pointcloud(
        pcd_path,
        data_dir,
        rig,
        traj,
        voxel_size=args.voxel_size,
        stride=args.stride,
        max_scans=args.max_scans,
        use_dyn_attitude=not args.no_dyn_attitude,
        apply_static_ground_green=False,
    )

    has_presegmented_ground = (pcd_path is not None) and bool(np.any(pcd_labels > 0))
    use_presegmented = has_presegmented_ground and (not args.force_resegment)

    live_ipm_enabled = has_masks and rig is not None and not args.no_live_ipm and not (use_presegmented and ipm_map_path is None)
    if has_masks and rig is None and not args.no_live_ipm and not use_presegmented:
        print("[Warn] --urdf or --tf-dir not provided; playing mask windows without live 3D IPM projection.")
    static_ipm_enabled = ipm_map_path is not None and not live_ipm_enabled and not use_presegmented
    if ipm_map_path is not None and live_ipm_enabled:
        print("[Warn] Both live camera masks and --ipm-map were provided; using live incremental IPM + CSF/RANSAC.")
    if use_presegmented:
        print(
            f"[PreSegmented] Using {int(np.count_nonzero(pcd_labels > 0)):,} already-segmented ground points "
            f"from {pcd_path.name} (skipping CSF+RANSAC)."
        )
        if args.no_progressive_ground:
            colors_static = np.asarray(pcd.colors)
            colors_static[pcd_labels > 0] = LIGHT_GREEN_RGB
            pcd.colors = o3d.utility.Vector3dVector(colors_static)
    elif (not live_ipm_enabled and not static_ipm_enabled) and np.any(pcd_labels > 0):
        colors_static = np.asarray(pcd.colors)
        colors_static[pcd_labels > 0] = LIGHT_GREEN_RGB
        pcd.colors = o3d.utility.Vector3dVector(colors_static)

    gps_alt_rel: tuple[np.ndarray, np.ndarray] | None = None
    if args.use_gps_alt:
        gps_path = find_sensor_csv(data_dir / "gps", ("data.csv", "gps.csv"))
        gps_data = load_gps_csv(gps_path)
        order = np.argsort(gps_data.timestamps_s)
        t_g = gps_data.timestamps_s[order]
        alt_g, _ = clean_altitude_series(t_g, gps_data.altitude[order])
        gps_alt_rel = (t_g, alt_g - alt_g[0])

    pcd_xyz = np.asarray(pcd.points, dtype=np.float64)
    is_ground_csf: np.ndarray | None = None
    z_ground_ref: np.ndarray | None = None
    if use_presegmented:
        is_ground_csf = pcd_labels > 0
        z_ground_ref = pcd_xyz[:, 2]
    elif not args.no_csf_ransac and (live_ipm_enabled or static_ipm_enabled):
        is_ground_csf, z_ground_ref, ground_stats = segment_ground_ransac_csf(
            pcd_xyz,
            cloth_resolution=args.cloth_resolution,
            cloth_threshold=args.cloth_threshold,
            cloth_iterations=args.cloth_iterations,
            cloth_rigidness=args.cloth_rigidness,
            ransac_tile_size=args.ransac_tile_size,
            ransac_distance=args.ransac_distance,
            ransac_iterations=args.ransac_iterations,
            min_normal_z=args.min_normal_z,
        )
        print(
            f"[Ground] CSF={ground_stats['csf_ground_points']:,}, "
            f"RANSAC={ground_stats['ransac_ground_points']:,}, "
            f"combined={int(is_ground_csf.sum()):,} / {len(pcd_xyz):,} pts"
        )

    sample_dt = min(0.05, 1.0 / max(args.fps, 1.0))
    timestamps, poses_xyz, yaws, rolls, pitches = _sample_trajectory(
        traj,
        rig,
        pcd_xyz,
        dt=sample_dt,
        z_offset=args.z_offset,
        use_dyn_attitude=not args.no_dyn_attitude,
        flat_z=args.flat_z,
        gps_alt_rel=gps_alt_rel,
        is_ground=is_ground_csf,
        z_ground_ref=z_ground_ref,
    )

    t0 = float(timestamps[0])
    t_end = float(timestamps[-1])
    duration = max(t_end - t0, 1e-3)

    live_ipm: _BaseIPMOverlay | None = None
    if use_presegmented and not args.no_progressive_ground:
        live_ipm = _SegmentedPCDProgressOverlay(
            pcd_xyz,
            pcd_labels,
            poses_xyz,
            yaws,
            timestamps,
            blue_colors,
            resolution=max(args.resolution, 0.12),
            reveal_ahead=args.fwd_max,
            reveal_behind=2.5,
            reveal_lat=args.lat,
            flat_z=args.flat_z,
        )
    elif live_ipm_enabled:
        assert rig is not None
        cameras = resolve_camera_inputs_from_args(args, rig, mask_dirs)
        if args.cam_height is None and args.base_height is None and not args.no_lidar_height:
            cameras = calibrate_camera_heights_from_lidar(
                cameras, rig, traj, data_dir / "lidar", use_dyn_attitude=not args.no_dyn_attitude
            )
        user_rot_override = (args.cam_pitch != 0.0) or (args.cam_yaw != 0.0) or (args.cam_roll != 0.0)
        if not args.no_extrinsic_calib and not user_rot_override:
            cameras = calibrate_camera_extrinsics_from_lidar(cameras, rig, traj, data_dir / "lidar")
        live_ipm = _LiveIPMSimulator(
            cameras,
            traj,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=timestamps,
            resolution=args.resolution,
            fwd_min=args.fwd_min,
            fwd_max=args.fwd_max,
            lat=args.lat,
            prob_threshold=args.prob_threshold,
            min_mask_frac=args.min_mask_frac,
            close_m=args.close_m,
            bridge_unseen_m=args.bridge_unseen_m,
            max_gsd_m=args.max_gsd,
            ground_z_min=args.ground_z_min,
            ground_z_max=args.ground_z_max,
            use_dyn_attitude=not args.no_dyn_attitude,
            lidar_dir=data_dir / "lidar",
            rig=rig,
            use_lidar_normal_plane=not args.no_lidar_normal,
            max_frames=args.max_frames,
            is_ground=is_ground_csf,
            z_ground_ref=z_ground_ref,
            flat_z=args.flat_z,
        )
    elif not args.no_topdown_map:
        live_ipm = _PathTopdownOverlay(
            pcd_xyz,
            poses_xyz,
            timestamps,
            blue_colors,
            resolution=max(args.resolution, 0.12),
            pcd_labels=pcd_labels,
        )
    elif static_ipm_enabled and ipm_map_path is not None:
        ipm_meta_path = (
            args.ipm_meta.expanduser().resolve()
            if args.ipm_meta is not None
            else (ipm_map_path.parent / "ipm_road_map_metadata.json")
        )
        live_ipm = _StaticIPMOverlay(
            ipm_map_path,
            ipm_meta_path,
            pcd_xyz,
            poses_xyz,
            blue_colors,
            poses_ts=timestamps,
            road_alpha_threshold=args.road_alpha_threshold,
            is_ground=is_ground_csf,
            z_ground_ref=z_ground_ref,
            ground_z_min=args.ground_z_min,
            ground_z_max=args.ground_z_max,
            flat_z=args.flat_z,
        )

    cart_mesh, base_verts = _create_gocart_mesh()
    axes_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.2)
    axes_verts = np.asarray(axes_mesh.vertices, dtype=np.float64).copy()

    path_lines = o3d.geometry.LineSet()
    path_lines.points = o3d.utility.Vector3dVector(poses_xyz + np.array([0.0, 0.0, 0.08]))
    if len(poses_xyz) > 1:
        segs = np.column_stack((np.arange(len(poses_xyz) - 1), np.arange(1, len(poses_xyz))))
        path_lines.lines = o3d.utility.Vector2iVector(segs)
        path_lines.paint_uniform_color([0.0, 0.85, 1.0])

    ipm_sheet_pcd = o3d.geometry.PointCloud()
    ipm_outline_ls = o3d.geometry.LineSet()
    _reset_overlay_geom(ipm_sheet_pcd, ipm_outline_ls, poses_xyz[0])

    mask_streams: list[dict] = []
    for side_idx, (side_name, mdir) in enumerate(mask_dirs.items()):
        title = f"{side_name.title()} Mask"
        mfiles = list_mask_files(mdir, max_frames=args.max_frames)
        m_pairs = sorted((parse_timestamp_s(p), p) for p in mfiles)
        mask_streams.append(
            {
                "title": title,
                "ts": np.array([tp[0] for tp in m_pairs], dtype=np.float64),
                "paths": [tp[1] for tp in m_pairs],
                "last_idx": -1,
                "win_x": 30 + side_idx * (int(args.mask_width) + 20),
                "win_y": 30,
                "win_init": False,
            }
        )
        print(f"[Masks:{title}] Loaded {len(m_pairs)} masks from {mdir}")

    def _pose_at_sim_t(sim_t: float) -> tuple[np.ndarray, float, float, float]:
        sim_c = float(np.clip(sim_t, t0, t_end))
        idx = int(np.searchsorted(timestamps, sim_c, side="right")) - 1
        idx = int(np.clip(idx, 0, len(timestamps) - 1))
        if idx < len(timestamps) - 1:
            dt_seg = max(float(timestamps[idx + 1] - timestamps[idx]), 1e-9)
            u = float(np.clip((sim_c - timestamps[idx]) / dt_seg, 0.0, 1.0))
            pos = (1.0 - u) * poses_xyz[idx] + u * poses_xyz[idx + 1]
            dyaw = math.atan2(math.sin(yaws[idx + 1] - yaws[idx]), math.cos(yaws[idx + 1] - yaws[idx]))
            yaw = float(yaws[idx] + u * dyaw)
            roll = float((1.0 - u) * rolls[idx] + u * rolls[idx + 1])
            pitch = float((1.0 - u) * pitches[idx] + u * pitches[idx + 1])
        else:
            pos = poses_xyz[idx].copy()
            yaw, roll, pitch = float(yaws[idx]), float(rolls[idx]), float(pitches[idx])
        return pos, yaw, roll, pitch

    def _read_mask_panel_bgr(st: dict, sim_t: float, target_w: int = 560) -> np.ndarray | None:
        ts_arr = st["ts"]
        if len(ts_arr) == 0:
            return None
        pos_i = int(np.searchsorted(ts_arr, sim_t))
        if pos_i <= 0:
            idx = 0
        elif pos_i >= len(ts_arr):
            idx = len(ts_arr) - 1
        else:
            idx = pos_i if abs(ts_arr[pos_i] - sim_t) < abs(sim_t - ts_arr[pos_i - 1]) else pos_i - 1
        if idx == st["last_idx"] and st.get("cached_bgr") is not None:
            return st["cached_bgr"]
        img = cv2.imread(str(st["paths"][idx]), cv2.IMREAD_COLOR)
        if img is None:
            return st.get("cached_bgr")
        h, w = img.shape[:2]
        if w != target_w:
            new_h = max(1, int(round(h * (target_w / float(w)))))
            img = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA if w > target_w else cv2.INTER_NEAREST)
        label = f"{st['title']} | t={ts_arr[idx] - t0:.2f}s | {idx + 1}/{len(ts_arr)}"
        cv2.rectangle(img, (6, 6), (min(img.shape[1] - 6, 430), 34), (15, 15, 15), -1)
        cv2.putText(img, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 255, 150), 1, cv2.LINE_AA)
        st["last_idx"] = idx
        st["cached_bgr"] = img
        return img

    def _finish_outputs(final_sim_t: float) -> None:
        if live_ipm is not None and (args.save_topdown_map is not None or args.output_dir is not None):
            out_dir = args.output_dir.expanduser().resolve() if args.output_dir is not None else None
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
            path_img = live_ipm.render_highres_path_map(live_ipm.last_mask_res, final_sim_t, t0)
            if args.save_topdown_map is not None:
                map_out = args.save_topdown_map.expanduser().resolve()
                write_image(map_out, path_img)
                print(f"[PathMap] Saved top-down path overlay: {map_out}")
            if out_dir is not None:
                p_out = out_dir / "topdown_path_map.png"
                write_image(p_out, path_img)
                print(f"[PathMap] Saved top-down path overlay: {p_out}")
                if isinstance(live_ipm, _LiveIPMSimulator) and live_ipm.obs_bounds is not None:
                    prob, seen, r0, c0 = live_ipm.acc.crop_observed(pad_px=20)
                    green_out = stylize_green_black(
                        prob,
                        seen,
                        prob_threshold=live_ipm.prob_threshold,
                        close_m=live_ipm.close_m,
                        edge_sigma_px=0.0,
                        padding_px=80,
                        resolution_m=live_ipm.resolution,
                        bridge_unseen_m=live_ipm.bridge_unseen_m,
                    )
                    ipm_out = out_dir / "ipm_road_map_green.png"
                    write_image(ipm_out, green_out)
                    spec = live_ipm.acc.grid_spec_for_crop(r0, c0, 80, green_out.shape[0], green_out.shape[1])
                    meta_out = out_dir / "ipm_road_map_metadata.json"
                    write_json(
                        meta_out,
                        {
                            "output_image": str(ipm_out),
                            "width_px": spec.width_px,
                            "height_px": spec.height_px,
                            "resolution_m_per_px": spec.resolution_m_per_px,
                            "east_min_m": spec.east_min_m,
                            "north_max_m": spec.north_max_m,
                            "events_applied": int(live_ipm.applied_count),
                            "sim_time_s": float(final_sim_t - t0),
                        },
                    )
                    print(f"[LiveIPM] Saved constructed IPM map: {ipm_out}")

    state = {
        "sim_t": t0,
        "playing": True,
        "speed": float(args.speed),
        "cam_mode": "follow_3p" if args.follow else "free",
        "show_ipm_geom": True,
        "last_wall": time.perf_counter(),
        "cur_pos": poses_xyz[0].copy(),
        "cur_yaw": float(yaws[0]),
        "bev_win_init": False,
        "follow_yaw_offset": 0.0,
        "follow_pitch": math.radians(20.0),
        "follow_zoom": 0.14,
        "topdown_zoom": 0.22,
        "follow_dist": 18.0,
        "topdown_dist": 32.0,
        "follow_pan": np.zeros(3, dtype=np.float64),
    }

    init_front = np.array([-0.3, -0.3, 0.9], dtype=np.float64)
    init_front /= np.linalg.norm(init_front)
    init_right = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), init_front)
    init_right /= np.linalg.norm(init_right)
    init_up = np.cross(init_front, init_right)
    init_up /= np.linalg.norm(init_up)

    if args.save_video is None:
        import open3d.visualization.gui as gui  # type: ignore
        import open3d.visualization.rendering as rendering  # type: ignore

        app = gui.Application.instance
        app.initialize()
        win_w, win_h = 1600, 960
        win = app.create_window("GoCart in LiDAR Space", win_w, win_h)

        scene_w = gui.SceneWidget()
        scene_w.scene = rendering.Open3DScene(win.renderer)
        scene_w.scene.set_background([0.04, 0.05, 0.07, 1.0])
        scene_w.scene.scene.enable_sun_light(False)
        scene_w.scene.scene.enable_indirect_light(True)
        scene_w.scene.scene.set_indirect_light_intensity(45000.0)
        win.add_child(scene_w)

        mat_pts = rendering.MaterialRecord()
        mat_pts.shader = "defaultUnlit"
        mat_pts.point_size = max(1.0, float(args.point_size))

        mat_line = rendering.MaterialRecord()
        mat_line.shader = "unlitLine"
        mat_line.line_width = 1.6

        mat_outline = rendering.MaterialRecord()
        mat_outline.shader = "unlitLine"
        mat_outline.line_width = 2.0

        mat_cart = rendering.MaterialRecord()
        mat_cart.shader = "defaultLit"

        # Split non-changing points onto GPU static buffer so only eligible road ground updates per frame
        if live_ipm is not None and live_ipm.enable_3d_overlay:
            if isinstance(live_ipm, _SegmentedPCDProgressOverlay):
                dyn_mask = (pcd_labels > 0).astype(bool)
            else:
                dyn_mask = live_ipm.pt_eligible
        else:
            dyn_mask = np.zeros(len(pcd_xyz), dtype=bool)

        static_idx = np.flatnonzero(~dyn_mask)
        dyn_idx = np.flatnonzero(dyn_mask)
        base_cols = np.asarray(pcd.colors, dtype=np.float32)

        if len(static_idx) > 0:
            static_tpcd = o3d.t.geometry.PointCloud(o3d.core.Tensor(pcd_xyz[static_idx].astype(np.float32)))
            static_tpcd.point.colors = o3d.core.Tensor(base_cols[static_idx])
            scene_w.scene.add_geometry("static_pcd", static_tpcd, mat_pts)

        dyn_tpcd: o3d.t.geometry.PointCloud | None = None
        if len(dyn_idx) > 0:
            dyn_tpcd = o3d.t.geometry.PointCloud(o3d.core.Tensor(pcd_xyz[dyn_idx].astype(np.float32)))
            dyn_tpcd.point.colors = o3d.core.Tensor(base_cols[dyn_idx])
            scene_w.scene.add_geometry("road_pcd", dyn_tpcd, mat_pts)

        scene_w.scene.add_geometry("path", path_lines, mat_line)
        scene_w.scene.add_geometry("cart", cart_mesh, mat_cart)
        scene_w.scene.add_geometry("axes", axes_mesh, mat_cart)

        show_masks = len(mask_streams) > 0
        show_topdown = live_ipm is not None and not args.no_topdown_map
        has_sidebar = show_masks or show_topdown

        mask_widgets: list[gui.ImageWidget] = []
        for st in mask_streams:
            init_im = o3d.geometry.Image(np.full((180, 320, 3), 16, dtype=np.uint8))
            iw = gui.ImageWidget(init_im)
            win.add_child(iw)
            mask_widgets.append(iw)

        topdown_widget: gui.ImageWidget | None = None
        if show_topdown:
            topdown_widget = gui.ImageWidget(o3d.geometry.Image(np.full((240, 320, 3), 16, dtype=np.uint8)))
            win.add_child(topdown_widget)

        btn_play = gui.Button("Pause")
        btn_follow = gui.Button("Follow (F)")
        btn_top = gui.Button("Top-Down (T)")
        btn_restart = gui.Button("Restart (R)")
        btn_slower = gui.Button("0.67x")
        btn_faster = gui.Button("1.5x")
        scrubber = gui.Slider(gui.Slider.DOUBLE)
        scrubber.set_limits(0.0, max(duration, 1e-3))
        status_lbl = gui.Label(f"t={duration:.1f}/{duration:.0f}s | 999.9x | (-999,-999)")

        ctrl_bar = gui.Horiz(6, gui.Margins(8, 6, 8, 6))
        for w_item in (btn_play, btn_follow, btn_top, btn_restart, btn_slower, btn_faster):
            ctrl_bar.add_child(w_item)
        ctrl_bar.add_child(scrubber)
        ctrl_bar.add_child(status_lbl)
        win.add_child(ctrl_bar)

        panel_dims: dict[str, object] = {"masks": [], "topdown": (320, 240)}
        sidebar_img_refs: dict[str, object] = {"masks": [None] * len(mask_widgets), "topdown": None}
        layout_dirty = [False]
        last_topdown_t = -1e12

        def _on_layout(_ctx) -> None:
            r = win.content_rect
            bar_h = 46
            scene_h = max(120, r.height - bar_h)
            if has_sidebar:
                side_w = max(360, min(520, int(round(0.28 * r.width))))
            else:
                side_w = 0
            scene_w.frame = gui.Rect(r.x, r.y, max(200, r.width - side_w), scene_h)
            ctrl_bar.frame = gui.Rect(r.x, r.y + scene_h, r.width, bar_h)

            if has_sidebar:
                sx = r.x + r.width - side_w
                sy = r.y
                gap = 4
                n_m = len(mask_widgets)
                if show_masks and show_topdown:
                    masks_total_h = int(round(scene_h * 0.54))
                    each_mh = max(80, (masks_total_h - gap * max(0, n_m)) // max(1, n_m))
                    m_dims: list[tuple[int, int]] = []
                    cy = sy
                    for iw in mask_widgets:
                        iw.frame = gui.Rect(sx, cy, side_w, each_mh)
                        m_dims.append((side_w, each_mh))
                        cy += each_mh + gap
                    panel_dims["masks"] = m_dims
                    td_h = max(80, (sy + scene_h) - cy)
                    if topdown_widget is not None:
                        topdown_widget.frame = gui.Rect(sx, cy, side_w, td_h)
                        panel_dims["topdown"] = (side_w, td_h)
                elif show_masks:
                    each_mh = max(80, (scene_h - gap * max(0, n_m - 1)) // max(1, n_m))
                    m_dims = []
                    cy = sy
                    for iw in mask_widgets:
                        iw.frame = gui.Rect(sx, cy, side_w, each_mh)
                        m_dims.append((side_w, each_mh))
                        cy += each_mh + gap
                    panel_dims["masks"] = m_dims
                elif show_topdown and topdown_widget is not None:
                    topdown_widget.frame = gui.Rect(sx, sy, side_w, scene_h)
                    panel_dims["topdown"] = (side_w, scene_h)
                layout_dirty[0] = True

            vf = scene_w.frame
            if vf.width > 0 and vf.height > 0:
                scene_w.scene.camera.set_projection(
                    60.0, float(vf.width) / float(vf.height), 0.25, 1500.0, rendering.Camera.FovType.Vertical
                )

        win.set_on_layout(_on_layout)

        cam_state = {
            "eye": poses_xyz[0] + init_front * 18.0,
            "center": poses_xyz[0].copy(),
            "up": init_up.copy(),
            "dist": 18.0,
        }

        def _push_cam() -> None:
            scene_w.look_at(cam_state["center"], cam_state["eye"], cam_state["up"])
            win.post_redraw()

        def _apply_camera_mode_gui(set_default: bool = False) -> None:
            mode = state["cam_mode"]
            pos = state["cur_pos"]
            if mode == "follow_3p":
                if set_default:
                    state["follow_dist"] = 14.0
                eff_yaw = state["cur_yaw"] + state["follow_yaw_offset"]
                fwd_xy = np.array([math.cos(eff_yaw), math.sin(eff_yaw), 0.0], dtype=np.float64)
                tilt = state["follow_pitch"]
                up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                front = -math.cos(tilt) * fwd_xy + math.sin(tilt) * up_z
                up_v = math.sin(tilt) * fwd_xy + math.cos(tilt) * up_z
                cart_fwd = np.array([math.cos(state["cur_yaw"]), math.sin(state["cur_yaw"]), 0.0], dtype=np.float64)
                center_v = pos + 1.5 * cart_fwd + np.array([0.0, 0.0, 0.45], dtype=np.float64) + state["follow_pan"]
                dist_v = state["follow_dist"]
                eye_v = center_v + dist_v * front
                cam_state.update({"eye": eye_v, "center": center_v, "up": up_v, "dist": dist_v})
                _push_cam()
            elif mode == "top_down":
                if set_default:
                    state["topdown_dist"] = 45.0
                center_v = pos + state["follow_pan"]
                dist_v = state["topdown_dist"]
                eye_v = center_v + np.array([0.0, 0.0, dist_v], dtype=np.float64)
                cam_state.update(
                    {
                        "eye": eye_v,
                        "center": center_v,
                        "up": np.array([0.0, 1.0, 0.0], dtype=np.float64),
                        "dist": dist_v,
                    }
                )
                _push_cam()

        def _reset_camera_gui() -> None:
            state["cam_mode"] = "free"
            center_v = state["cur_pos"].copy()
            dist_v = 24.0
            eye_v = center_v + init_front * dist_v
            cam_state.update({"eye": eye_v, "center": center_v, "up": init_up.copy(), "dist": dist_v})
            _push_cam()

        scene_w.setup_camera(60.0, pcd.get_axis_aligned_bounding_box(), poses_xyz[0])
        _reset_camera_gui()
        if args.follow:
            state["cam_mode"] = "follow_3p"
            _apply_camera_mode_gui(set_default=True)

        pcd_stub = o3d.geometry.PointCloud()
        last_outline_segs = 0
        dragging = {"btn": None, "last_x": 0.0, "last_y": 0.0}

        def _update_status_lbl(sim_t: float, pos: np.ndarray) -> None:
            status_lbl.text = (
                f"t={sim_t - t0:.1f}/{duration:.0f}s | {state['speed']:.1f}x | ({pos[0]:.0f},{pos[1]:.0f})"
            )

        def _sync_sidebar_images(sim_t: float, force_topdown: bool = False, refresh_road: bool = False) -> None:
            nonlocal last_topdown_t
            m_dims = panel_dims.get("masks", [])
            m_refs = sidebar_img_refs["masks"]
            for i, st in enumerate(mask_streams):
                prev_idx = st["last_idx"]
                bgr = _read_mask_panel_bgr(st, sim_t, target_w=max(320, int(args.mask_width)))
                if bgr is not None and (st["last_idx"] != prev_idx or force_topdown or m_refs[i] is None):
                    pw, ph = m_dims[i] if i < len(m_dims) else (420, 240)
                    rgb_panel = fit_bgr_into_panel(bgr, pw, ph)
                    o3d_im = o3d.geometry.Image(rgb_panel)
                    m_refs[i] = o3d_im
                    mask_widgets[i].update_image(o3d_im)

            if show_topdown and topdown_widget is not None and live_ipm is not None:
                if force_topdown or refresh_road or sidebar_img_refs["topdown"] is None or abs(sim_t - last_topdown_t) >= 0.08:
                    bev_bgr = live_ipm.render_2d_overlay(
                        live_ipm.last_mask_res,
                        state["cur_pos"],
                        state["cur_yaw"],
                        sim_t,
                        t0,
                        refresh_road=refresh_road,
                    )
                    tw, th = panel_dims.get("topdown", (420, 340))
                    rgb_td = fit_bgr_into_panel(bev_bgr, tw, th)
                    o3d_td = o3d.geometry.Image(rgb_td)
                    sidebar_img_refs["topdown"] = o3d_td
                    topdown_widget.update_image(o3d_td)
                    last_topdown_t = sim_t

        def _apply_pose_gui(sim_t: float, force_scene: bool = False) -> None:
            nonlocal last_outline_segs
            pos, yaw, roll, pitch = _pose_at_sim_t(sim_t)
            r = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = r
            T[:3, 3] = pos
            scene_w.scene.set_geometry_transform("cart", T)
            scene_w.scene.set_geometry_transform("axes", T)
            state["cur_pos"] = pos
            state["cur_yaw"] = yaw

            changed = False
            if live_ipm is not None:
                changed = live_ipm.sync_to_time(sim_t)
                if live_ipm.enable_3d_overlay and (changed or force_scene or not getattr(live_ipm, "_scene_initialized", False)):
                    live_ipm.update_3d_scene(pcd_stub, ipm_sheet_pcd, ipm_outline_ls, state["show_ipm_geom"])
                    live_ipm._scene_initialized = True
                    if dyn_tpcd is not None:
                        dyn_tpcd.point.colors = o3d.core.Tensor(live_ipm.colors_buf[dyn_idx].astype(np.float32))
                        scene_w.scene.scene.update_geometry("road_pcd", dyn_tpcd, rendering.Scene.UPDATE_COLORS_FLAG)
                    has_ol = state["show_ipm_geom"] and len(ipm_outline_ls.lines) > 1
                    if scene_w.scene.has_geometry("outline"):
                        scene_w.scene.remove_geometry("outline")
                    if has_ol:
                        scene_w.scene.add_geometry("outline", ipm_outline_ls, mat_outline)
                        last_outline_segs = len(ipm_outline_ls.lines)
                    else:
                        last_outline_segs = 0

            _sync_sidebar_images(sim_t, force_topdown=force_scene or layout_dirty[0], refresh_road=changed)
            layout_dirty[0] = False
            if state["cam_mode"] != "free":
                _apply_camera_mode_gui(set_default=False)
            scrub_val = float(np.clip(sim_t - t0, 0.0, duration))
            last_prog_scrub[0] = scrub_val
            scrubber.double_value = scrub_val
            _update_status_lbl(sim_t, pos)
            win.post_redraw()

        def _toggle_play_gui() -> None:
            state["playing"] = not state["playing"]
            state["last_wall"] = time.perf_counter()
            btn_play.text = "Pause" if state["playing"] else "Play"

        def _restart_gui() -> None:
            state["sim_t"] = t0
            _apply_pose_gui(t0, force_scene=True)

        def _toggle_follow_gui() -> None:
            state["cam_mode"] = "free" if state["cam_mode"] == "follow_3p" else "follow_3p"
            if state["cam_mode"] == "follow_3p":
                state["follow_yaw_offset"] = 0.0
                state["follow_pitch"] = math.radians(20.0)
                state["follow_pan"] = np.zeros(3, dtype=np.float64)
                _apply_camera_mode_gui(set_default=True)
            else:
                cam_state["dist"] = max(0.5, float(np.linalg.norm(cam_state["center"] - cam_state["eye"])))

        def _toggle_top_gui() -> None:
            state["cam_mode"] = "free" if state["cam_mode"] == "top_down" else "top_down"
            if state["cam_mode"] == "top_down":
                state["follow_pan"] = np.zeros(3, dtype=np.float64)
                _apply_camera_mode_gui(set_default=True)
            else:
                cam_state["dist"] = max(0.5, float(np.linalg.norm(cam_state["center"] - cam_state["eye"])))

        def _scale_speed_gui(factor: float) -> None:
            state["speed"] = float(np.clip(state["speed"] * factor, 0.05, 1000.0))
            _update_status_lbl(state["sim_t"], state["cur_pos"])
            win.post_redraw()

        def _step_gui(delta_s: float) -> None:
            state["playing"] = False
            btn_play.text = "Play"
            state["sim_t"] = float(np.clip(state["sim_t"] + delta_s, t0, t_end))
            _apply_pose_gui(state["sim_t"], force_scene=True)

        last_prog_scrub = [0.0]

        def _on_scrub(val: float) -> None:
            # Dear ImGui can fire on_value_changed asynchronously after programmatic double_value writes.
            if abs(float(val) - last_prog_scrub[0]) <= max(1e-2, 5e-4 * duration):
                return
            last_prog_scrub[0] = float(val)
            state["sim_t"] = float(np.clip(t0 + float(val), t0, t_end))
            state["last_wall"] = time.perf_counter()
            _apply_pose_gui(state["sim_t"], force_scene=True)

        btn_play.set_on_clicked(_toggle_play_gui)
        btn_follow.set_on_clicked(_toggle_follow_gui)
        btn_top.set_on_clicked(_toggle_top_gui)
        btn_restart.set_on_clicked(_restart_gui)
        btn_slower.set_on_clicked(lambda: _scale_speed_gui(1.0 / 1.5))
        btn_faster.set_on_clicked(lambda: _scale_speed_gui(1.5))
        scrubber.set_on_value_changed(_on_scrub)

        def _on_mouse(ev: gui.MouseEvent) -> gui.Widget.EventCallbackResult:
            mt = ev.type
            if mt == gui.MouseEvent.Type.WHEEL:
                if ev.wheel_dy != 0:
                    factor = math.exp(-float(ev.wheel_dy) * 0.12)
                    if state["cam_mode"] == "follow_3p":
                        state["follow_dist"] = float(np.clip(state["follow_dist"] * factor, 1.5, 400.0))
                        _apply_camera_mode_gui(set_default=False)
                    elif state["cam_mode"] == "top_down":
                        state["topdown_dist"] = float(np.clip(state["topdown_dist"] * factor, 3.0, 600.0))
                        _apply_camera_mode_gui(set_default=False)
                    else:
                        fwd = cam_state["center"] - cam_state["eye"]
                        fn = max(float(np.linalg.norm(fwd)), 1e-6)
                        new_dist = float(np.clip(fn * factor, 0.5, 800.0))
                        cam_state["eye"] = cam_state["center"] - (fwd / fn) * new_dist
                        cam_state["dist"] = new_dist
                        _push_cam()
                return gui.Widget.EventCallbackResult.CONSUMED

            if mt == gui.MouseEvent.Type.BUTTON_DOWN:
                if ev.is_button_down(gui.MouseButton.LEFT):
                    dragging["btn"] = "left"
                elif ev.is_button_down(gui.MouseButton.MIDDLE):
                    dragging["btn"] = "middle"
                elif ev.is_button_down(gui.MouseButton.RIGHT):
                    dragging["btn"] = "right"
                dragging["last_x"] = float(ev.x)
                dragging["last_y"] = float(ev.y)
                return gui.Widget.EventCallbackResult.CONSUMED

            if mt == gui.MouseEvent.Type.BUTTON_UP:
                dragging["btn"] = None
                return gui.Widget.EventCallbackResult.CONSUMED

            if mt == gui.MouseEvent.Type.DRAG:
                dx = float(ev.x) - dragging["last_x"]
                dy = float(ev.y) - dragging["last_y"]
                dragging["last_x"] = float(ev.x)
                dragging["last_y"] = float(ev.y)
                if dx == 0.0 and dy == 0.0:
                    return gui.Widget.EventCallbackResult.CONSUMED

                shift = ev.is_modifier_down(gui.KeyModifier.SHIFT)
                ctrl = ev.is_modifier_down(gui.KeyModifier.CTRL)
                btn = dragging["btn"]
                is_pan = (btn == "middle") or (btn == "left" and shift and not ctrl)
                is_roll = (btn == "left" and ctrl)
                is_orbit = (btn == "left" and not shift and not ctrl)

                if is_orbit:
                    if state["cam_mode"] == "top_down":
                        state["cam_mode"] = "follow_3p"
                        state["follow_pitch"] = math.radians(84.0)
                        state["follow_yaw_offset"] = 0.0
                    if state["cam_mode"] == "follow_3p":
                        state["follow_yaw_offset"] -= dx * 0.0055
                        state["follow_pitch"] = float(
                            np.clip(state["follow_pitch"] - dy * 0.0055, math.radians(2.0), math.radians(88.0))
                        )
                        _apply_camera_mode_gui(set_default=False)
                    else:
                        eye_n, cen_n, up_n = orbit_lookat_pose(cam_state["eye"], cam_state["center"], cam_state["up"], dx, dy)
                        cam_state["eye"], cam_state["center"], cam_state["up"] = eye_n, cen_n, up_n
                        _push_cam()
                elif is_pan:
                    if state["cam_mode"] != "free":
                        fwd = cam_state["center"] - cam_state["eye"]
                        fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
                        right = np.cross(fwd, cam_state["up"])
                        right /= max(float(np.linalg.norm(right)), 1e-8)
                        c_up = np.cross(right, fwd)
                        step = max(0.0014 * cam_state["dist"], 0.004)
                        state["follow_pan"] = state["follow_pan"] - (dx * step) * right + (dy * step) * c_up
                        _apply_camera_mode_gui(set_default=False)
                    else:
                        eye_n, cen_n = pan_lookat_pose(
                            cam_state["eye"], cam_state["center"], cam_state["up"], dx, dy, cam_state["dist"]
                        )
                        cam_state["eye"], cam_state["center"] = eye_n, cen_n
                        _push_cam()
                elif is_roll and state["cam_mode"] == "free":
                    rf = scene_w.frame
                    cx = rf.x + 0.5 * rf.width
                    cy = rf.y + 0.5 * rf.height
                    prev_x = float(ev.x) - dx
                    prev_y = float(ev.y) - dy
                    r_cur = math.hypot(ev.x - cx, ev.y - cy)
                    r_prev = math.hypot(prev_x - cx, prev_y - cy)
                    if r_cur > 10.0 and r_prev > 10.0:
                        theta = math.atan2(math.sin(math.atan2(-(ev.y - cy), ev.x - cx) - math.atan2(-(prev_y - cy), prev_x - cx)),
                                           math.cos(math.atan2(-(ev.y - cy), ev.x - cx) - math.atan2(-(prev_y - cy), prev_x - cx)))
                    else:
                        theta = -dx * 0.005
                    cam_state["up"] = roll_lookat_pose(cam_state["eye"], cam_state["center"], cam_state["up"], theta)
                    _push_cam()
                elif btn == "right":
                    factor = math.exp(dy * 0.008)
                    if state["cam_mode"] == "follow_3p":
                        state["follow_dist"] = float(np.clip(state["follow_dist"] * factor, 1.5, 400.0))
                        _apply_camera_mode_gui(set_default=False)
                    elif state["cam_mode"] == "top_down":
                        state["topdown_dist"] = float(np.clip(state["topdown_dist"] * factor, 3.0, 600.0))
                        _apply_camera_mode_gui(set_default=False)
                    else:
                        fwd = cam_state["center"] - cam_state["eye"]
                        fn = max(float(np.linalg.norm(fwd)), 1e-6)
                        new_dist = float(np.clip(fn * factor, 0.5, 800.0))
                        cam_state["eye"] = cam_state["center"] - (fwd / fn) * new_dist
                        cam_state["dist"] = new_dist
                        _push_cam()
                return gui.Widget.EventCallbackResult.CONSUMED

            return gui.Widget.EventCallbackResult.IGNORED

        scene_w.set_on_mouse(_on_mouse)

        running_flag = [True]

        def _on_key(ev: gui.KeyEvent) -> bool:
            if ev.type != gui.KeyEvent.Type.DOWN:
                return False
            k = ev.key
            if k in (gui.KeyName.SPACE, gui.KeyName.P):
                _toggle_play_gui()
                return True
            if k == gui.KeyName.F:
                _toggle_follow_gui()
                return True
            if k == gui.KeyName.T:
                _toggle_top_gui()
                return True
            if k == gui.KeyName.R:
                _restart_gui()
                return True
            if k == gui.KeyName.C:
                _reset_camera_gui()
                return True
            if k == gui.KeyName.M and live_ipm is not None:
                state["show_ipm_geom"] = not state["show_ipm_geom"]
                _apply_pose_gui(state["sim_t"], force_scene=True)
                return True
            if k == gui.KeyName.LEFT_BRACKET:
                _step_gui(-1.0)
                return True
            if k == gui.KeyName.RIGHT_BRACKET:
                _step_gui(1.0)
                return True
            if k == gui.KeyName.LEFT:
                _step_gui(-sample_dt)
                return True
            if k == gui.KeyName.RIGHT:
                _step_gui(sample_dt)
                return True
            if k in (gui.KeyName.EQUALS, gui.KeyName.PLUS):
                _scale_speed_gui(1.5)
                return True
            if k == gui.KeyName.MINUS:
                _scale_speed_gui(1.0 / 1.5)
                return True
            if k in (gui.KeyName.Q, gui.KeyName.ESCAPE):
                running_flag[0] = False
                return True
            return False

        win.set_on_key(_on_key)
        win.set_on_close(lambda: (running_flag.__setitem__(0, False), True)[1])

        should_loop = not args.no_loop
        print(
            "[Player] Unified Dashboard (pcl_viewer Controls | Continuous Loop ON):\n"
            "  Left-drag: Orbit | Shift+Left-drag or Middle-drag: Pan | Ctrl+Left-drag: Roll/Spin\n"
            "  Scroll Up/Down or Right-drag Up/Down: Zoom In/Out\n"
            "  Space/P: Play/Pause | F: 3rd-Person Follow | T: Top-Down | M: Outline | R: Restart | Q/Esc: Quit"
        )
        print(f"[Player] Duration: {duration:.1f}s | Speed: {state['speed']:.2f}x | Loop: {'ON' if should_loop else 'OFF'}")

        # Initial layout + initial pose sync
        app.run_one_tick()
        _apply_pose_gui(t0, force_scene=True)
        layout_dirty[0] = False
        state["last_wall"] = time.perf_counter()

        try:
            while running_flag[0] and app.run_one_tick():
                now = time.perf_counter()
                wall_dt = min(now - state["last_wall"], 0.25)
                state["last_wall"] = now
                if layout_dirty[0] and not state["playing"]:
                    layout_dirty[0] = False
                    _sync_sidebar_images(state["sim_t"], force_topdown=True)
                    win.post_redraw()
                if state["playing"]:
                    next_t = state["sim_t"] + wall_dt * state["speed"]
                    if next_t >= t_end:
                        if should_loop:
                            next_t = t0 + ((next_t - t_end) % max(duration, 1e-3))
                        else:
                            next_t = t_end
                            state["playing"] = False
                            btn_play.text = "Play"
                    if next_t != state["sim_t"]:
                        state["sim_t"] = next_t
                        _apply_pose_gui(next_t)
                time.sleep(0.004)
        finally:
            print()
            _finish_outputs(state["sim_t"])
            win.close()
            app.run_one_tick()
        return

    # Headless video recording path (--save-video) with matching side-by-side masks + topdown sidebar
    vis = o3d.visualization.VisualizerWithKeyCallback()
    side_vid_w = 420 if (mask_streams or (live_ipm is not None and not args.no_topdown_map)) else 0
    vis_w, vis_h = 1180, 900
    win_w, win_h = vis_w + side_vid_w, vis_h
    vis.create_window(window_name="GoCart in LiDAR Space", width=vis_w, height=vis_h)
    vis.add_geometry(pcd)
    vis.add_geometry(path_lines)
    if live_ipm is not None and live_ipm.enable_3d_overlay:
        vis.add_geometry(ipm_sheet_pcd)
        vis.add_geometry(ipm_outline_ls)
    vis.add_geometry(cart_mesh)
    vis.add_geometry(axes_mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.04, 0.05, 0.07])
    opt.point_size = float(args.point_size)
    vc = vis.get_view_control()

    def _apply_pose_vid(sim_t: float, visualizer: o3d.visualization.VisualizerWithKeyCallback | None = None) -> None:
        pos, yaw, roll, pitch = _pose_at_sim_t(sim_t)
        r = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
        cart_mesh.vertices = o3d.utility.Vector3dVector((base_verts @ r.T) + pos)
        cart_mesh.compute_vertex_normals()
        axes_mesh.vertices = o3d.utility.Vector3dVector((axes_verts @ r.T) + pos)
        state["cur_pos"] = pos
        state["cur_yaw"] = yaw
        if live_ipm is not None and visualizer is not None:
            changed = live_ipm.sync_to_time(sim_t)
            if live_ipm.enable_3d_overlay and (changed or not getattr(live_ipm, "_scene_initialized", False)):
                live_ipm.update_3d_scene(pcd, ipm_sheet_pcd, ipm_outline_ls, state["show_ipm_geom"])
                live_ipm._scene_initialized = True
                visualizer.update_geometry(pcd)
                visualizer.update_geometry(ipm_sheet_pcd)
                visualizer.update_geometry(ipm_outline_ls)

    def _apply_cam_vid(set_default_zoom: bool = False) -> None:
        pos = state["cur_pos"]
        if state["cam_mode"] == "follow_3p":
            if set_default_zoom:
                state["follow_zoom"] = 0.14
            eff_yaw = state["cur_yaw"] + state["follow_yaw_offset"]
            fwd_xy = np.array([math.cos(eff_yaw), math.sin(eff_yaw), 0.0], dtype=np.float64)
            tilt = state["follow_pitch"]
            up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            front = -math.cos(tilt) * fwd_xy + math.sin(tilt) * up_z
            up = math.sin(tilt) * fwd_xy + math.cos(tilt) * up_z
            cart_fwd = np.array([math.cos(state["cur_yaw"]), math.sin(state["cur_yaw"]), 0.0], dtype=np.float64)
            vc.set_lookat(pos + 1.5 * cart_fwd + np.array([0.0, 0.0, 0.45], dtype=np.float64) + state["follow_pan"])
            vc.set_front(front)
            vc.set_up(up)
            vc.set_zoom(state["follow_zoom"])
        else:
            vc.set_lookat(pos)
            vc.set_front(init_front)
            vc.set_up(init_up)
            vc.set_zoom(0.18)

    _apply_pose_vid(t0, vis)
    _apply_cam_vid(set_default_zoom=True)

    vid_path = args.save_video.expanduser().resolve()
    vid_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if vid_path.suffix.lower() == ".mp4" else "XVID"))
    video_writer = cv2.VideoWriter(str(vid_path), fourcc, float(args.fps), (win_w, win_h))
    print(f"[Video] Recording dashboard layout to {vid_path} (speed={state['speed']:.2f}x)...")

    def _compose_video_frame() -> np.ndarray:
        buf = vis.capture_screen_float_buffer(do_render=False)
        frame_rgb = np.clip(np.asarray(buf) * 255.0, 0, 255).astype(np.uint8)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if frame_bgr.shape[1] != vis_w or frame_bgr.shape[0] != vis_h:
            frame_bgr = cv2.resize(frame_bgr, (vis_w, vis_h), interpolation=cv2.INTER_AREA)
        if side_vid_w <= 0:
            return frame_bgr

        sidebar = np.full((vis_h, side_vid_w, 3), (14, 16, 20), dtype=np.uint8)
        has_td = live_ipm is not None and not args.no_topdown_map
        n_m = len(mask_streams)
        gap = 4
        if n_m > 0 and has_td:
            mh_tot = int(round(vis_h * 0.54))
            each_mh = max(60, (mh_tot - gap * n_m) // n_m)
            cy = 0
            for st in mask_streams:
                bgr = _read_mask_panel_bgr(st, state["sim_t"], target_w=side_vid_w)
                if bgr is not None:
                    rgb_p = fit_bgr_into_panel(bgr, side_vid_w, each_mh)
                    sidebar[cy : cy + each_mh, :] = cv2.cvtColor(rgb_p, cv2.COLOR_RGB2BGR)
                cy += each_mh + gap
            td_h = max(60, vis_h - cy)
            bev_bgr = live_ipm.render_2d_overlay(
                live_ipm.last_mask_res, state["cur_pos"], state["cur_yaw"], state["sim_t"], t0
            )
            rgb_td = fit_bgr_into_panel(bev_bgr, side_vid_w, td_h)
            sidebar[cy : cy + td_h, :] = cv2.cvtColor(rgb_td, cv2.COLOR_RGB2BGR)
        elif has_td and live_ipm is not None:
            bev_bgr = live_ipm.render_2d_overlay(
                live_ipm.last_mask_res, state["cur_pos"], state["cur_yaw"], state["sim_t"], t0
            )
            rgb_td = fit_bgr_into_panel(bev_bgr, side_vid_w, vis_h)
            sidebar[:, :] = cv2.cvtColor(rgb_td, cv2.COLOR_RGB2BGR)
        elif n_m > 0:
            each_mh = max(60, (vis_h - gap * max(0, n_m - 1)) // n_m)
            cy = 0
            for st in mask_streams:
                bgr = _read_mask_panel_bgr(st, state["sim_t"], target_w=side_vid_w)
                if bgr is not None:
                    rgb_p = fit_bgr_into_panel(bgr, side_vid_w, each_mh)
                    sidebar[cy : cy + each_mh, :] = cv2.cvtColor(rgb_p, cv2.COLOR_RGB2BGR)
                cy += each_mh + gap
        return np.hstack((frame_bgr, sidebar))

    try:
        while vis.poll_events():
            next_t = state["sim_t"] + (1.0 / max(args.fps, 1.0)) * state["speed"]
            finished = next_t >= t_end
            state["sim_t"] = t_end if finished else next_t
            _apply_pose_vid(state["sim_t"], vis)
            vis.update_geometry(cart_mesh)
            vis.update_geometry(axes_mesh)
            _apply_cam_vid(set_default_zoom=False)
            vis.update_renderer()
            video_writer.write(_compose_video_frame())
            if finished:
                break
    finally:
        print()
        video_writer.release()
        _finish_outputs(state["sim_t"])
        vis.destroy_window()


if __name__ == "__main__":
    main()
