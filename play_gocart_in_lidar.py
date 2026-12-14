#!/usr/bin/env python3
"""Interactive 3D test player: visualize the gocart moving by timestamp inside the LiDAR point cloud."""

from __future__ import annotations

import argparse
import ctypes
import math
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from ipm_pipeline import (
    FusedTrajectory,
    SensorRig,
    fit_local_ground_plane,
    level_points_to_enu,
    load_fused_trajectory,
    load_labeled_pointcloud,
    load_pcd_xyzi,
    load_sensor_rig,
    parse_timestamp_s,
    rot_x,
    rot_y,
    rot_z,
    transform_scan_to_level,
)
from ipm_pipeline.io import find_sensor_csv, list_mask_files, load_gps_csv
from clean_gps_altitude import clean_altitude_series


class _X11ModQuery:
    """Non-intrusive X11 modifier state reader (Shift / Ctrl) that never swallows GLFW keys."""

    def __init__(self) -> None:
        self._ok = False
        self._x11 = None
        self._dpy = None
        self._root = 0
        try:
            x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
            x11.XDefaultRootWindow.restype = ctypes.c_ulong
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            x11.XCloseDisplay.restype = ctypes.c_int
            x11.XQueryPointer.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.POINTER(ctypes.c_ulong),
                ctypes.POINTER(ctypes.c_ulong),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint),
            ]
            dpy = x11.XOpenDisplay(None)
            if dpy:
                self._x11 = x11
                self._dpy = dpy
                self._root = x11.XDefaultRootWindow(dpy)
                self._r_ret = ctypes.c_ulong()
                self._c_ret = ctypes.c_ulong()
                self._rx = ctypes.c_int()
                self._ry = ctypes.c_int()
                self._wx = ctypes.c_int()
                self._wy = ctypes.c_int()
                self._mask = ctypes.c_uint()
                self._ok = True
        except Exception:
            self._ok = False

    def query(self) -> tuple[bool, bool] | None:
        if not self._ok or self._x11 is None or self._dpy is None:
            return None
        self._x11.XQueryPointer(
            self._dpy,
            self._root,
            ctypes.byref(self._r_ret),
            ctypes.byref(self._c_ret),
            ctypes.byref(self._rx),
            ctypes.byref(self._ry),
            ctypes.byref(self._wx),
            ctypes.byref(self._wy),
            ctypes.byref(self._mask),
        )
        m = self._mask.value
        return bool(m & 1), bool(m & 4)  # X11 ShiftMask = 1, ControlMask = 4

    def close(self) -> None:
        if self._ok and self._x11 is not None and self._dpy is not None:
            self._x11.XCloseDisplay(self._dpy)
            self._dpy = None
            self._ok = False


def _height_colormap(z_vals: np.ndarray) -> np.ndarray:
    """Map Z values (m) to RGB [0, 1] using a clean elevation gradient."""
    z_lo = float(np.percentile(z_vals, 2))
    z_hi = max(z_lo + 1.0, float(np.percentile(z_vals, 98)))
    t = np.clip((z_vals - z_lo) / (z_hi - z_lo), 0.0, 1.0)
    r = np.clip(1.6 * t - 0.35, 0.18, 1.0)
    g = np.clip(1.2 - np.abs(t - 0.45) * 1.8, 0.20, 0.95)
    b = np.clip(0.95 - 1.3 * t, 0.15, 0.95)
    return np.column_stack((r, g, b)).astype(np.float64)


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
    """Assemble raw .pcd scans into one ENU point cloud colored by height."""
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
    rgb = _height_colormap(xyz[:, 2])
    return xyz, rgb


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
) -> o3d.geometry.PointCloud:
    """Load pre-stitched .pcd/.ply or build from raw LiDAR scans."""
    if pcd_path is not None:
        print(f"[Load] Reading point cloud: {pcd_path}")
        xyz, _, _, rgb_u8 = load_labeled_pointcloud(pcd_path)
        finite = np.isfinite(xyz).all(axis=1)
        xyz = xyz[finite]
        rgb_u8 = rgb_u8[finite]
        if len(xyz) == 0:
            raise RuntimeError(f"Point cloud is empty: {pcd_path}")
        has_color = not np.all(rgb_u8 == rgb_u8[0])
        colors = (rgb_u8.astype(np.float64) / 255.0) if has_color else _height_colormap(xyz[:, 2])
    else:
        if rig is None:
            raise ValueError("Provide either --pcd <file.pcd> or --urdf/--tf-dir to stitch raw scans.")
        lidar_dir = data_dir / "lidar"
        xyz, colors = _build_stitched_cloud_from_scans(
            lidar_dir, rig, traj, stride=stride, max_scans=max_scans, use_dyn_attitude=use_dyn_attitude
        )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    if voxel_size > 0.0:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"[Scene] Ready: {len(pcd.points):,} points in 3D view.")
    return pcd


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

    if not flat_z and gps_alt_rel is None:
        from scipy.spatial import cKDTree  # type: ignore

        xy_tree = cKDTree(pcd_xyz[:, :2])
        raw_z = np.empty(len(timestamps), dtype=np.float64)
    else:
        xy_tree = None
        raw_z = None

    for i, t in enumerate(timestamps):
        e, n, yaw, roll, pitch = traj.pose_at(float(t))
        if not use_dyn_attitude:
            roll, pitch = 0.0, 0.0
        cy, sy = math.cos(yaw), math.sin(yaw)
        base_e = e - (cy * gps_xy[0] - sy * gps_xy[1])
        base_n = n - (sy * gps_xy[0] + cy * gps_xy[1])

        if xy_tree is not None and raw_z is not None:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset folder containing gps/, imu/, and optional lidar/.")
    ap.add_argument("--pcd", type=Path, default=None, help="Stitched .pcd or .ply map to display (optional; otherwise built from lidar/).")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--urdf", type=Path, default=None, help="Rover .urdf file for exact sensor offsets & IMU rotation.")
    src.add_argument("--tf-dir", type=Path, default=None, help="Optional legacy tf/ folder.")
    ap.add_argument("--voxel-size", type=float, default=0.10, help="Display voxel downsample size in meters (0 keeps all points).")
    ap.add_argument("--stride", type=int, default=2, help="Scan stride when building map from raw lidar/ folder.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional scan limit when building map from raw lidar/ folder.")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 5.0 speeds playback up by 5x).")
    ap.add_argument("--fps", type=float, default=20.0, help="Target animation rate in frames per second.")
    ap.add_argument("--point-size", type=float, default=2.0, help="Rendered point size in pixels.")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Extra vertical offset (m) for gocart model above road surface.")
    ap.add_argument("--flat-z", action="store_true", help="Keep gocart Z flat at 0.0 (+ --z-offset) without tracking point cloud Z.")
    ap.add_argument("--use-gps-alt", action="store_true", help="Drive gocart Z from cleaned GPS altitude delta instead of point cloud ground Z.")
    ap.add_argument("--follow", action="store_true", help="Follow the gocart with the 3D camera.")
    ap.add_argument("--loop", action="store_true", help="Loop playback automatically when reaching the end.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Ignore IMU roll/pitch tilt when orienting the gocart.")
    ap.add_argument("--left-masks", type=Path, default=None, help="Optional folder of timestamped left camera masks to play in sync.")
    ap.add_argument("--right-masks", type=Path, default=None, help="Optional folder of timestamped right camera masks to play in sync.")
    ap.add_argument("--mask-width", type=int, default=640, help="Display width (px) for each synchronized mask window.")
    ap.add_argument("--save-video", type=Path, default=None, help="Optional .mp4/.avi path to record the animation.")
    args = ap.parse_args()

    if args.speed <= 0.0:
        ap.error("--speed must be > 0.")

    data_dir = args.data_dir.expanduser().resolve()
    pcd_path = args.pcd.expanduser().resolve() if args.pcd else None

    rig: SensorRig | None = None
    if args.urdf is not None or args.tf_dir is not None:
        rig = load_sensor_rig(
            urdf_path=args.urdf.expanduser().resolve() if args.urdf else None,
            tf_dir=args.tf_dir.expanduser().resolve() if args.tf_dir else None,
            camera_names=(),
            require_lidar=(pcd_path is None),
        )

    traj = load_fused_trajectory(data_dir, rig=rig)
    pcd = _load_static_pointcloud(
        pcd_path,
        data_dir,
        rig,
        traj,
        voxel_size=args.voxel_size,
        stride=args.stride,
        max_scans=args.max_scans,
        use_dyn_attitude=not args.no_dyn_attitude,
    )

    gps_alt_rel: tuple[np.ndarray, np.ndarray] | None = None
    if args.use_gps_alt:
        gps_path = find_sensor_csv(data_dir / "gps", ("data.csv", "gps.csv"))
        gps_data = load_gps_csv(gps_path)
        order = np.argsort(gps_data.timestamps_s)
        t_g = gps_data.timestamps_s[order]
        alt_g, _ = clean_altitude_series(t_g, gps_data.altitude[order])
        gps_alt_rel = (t_g, alt_g - alt_g[0])

    pcd_xyz = np.asarray(pcd.points, dtype=np.float64)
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
    )

    t0 = float(timestamps[0])
    t_end = float(timestamps[-1])
    duration = max(t_end - t0, 1e-3)

    cart_mesh, base_verts = _create_gocart_mesh()
    axes_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.2)
    axes_verts = np.asarray(axes_mesh.vertices, dtype=np.float64).copy()

    mask_streams: list[dict] = []
    for side_idx, (side_name, raw_dir) in enumerate((("Left Mask", args.left_masks), ("Right Mask", args.right_masks))):
        if raw_dir is None:
            continue
        mdir = raw_dir.expanduser().resolve()
        mfiles = list_mask_files(mdir)
        m_pairs = sorted((parse_timestamp_s(p), p) for p in mfiles)
        m_ts = np.array([tp[0] for tp in m_pairs], dtype=np.float64)
        m_paths = [tp[1] for tp in m_pairs]
        mask_streams.append(
            {
                "title": side_name,
                "ts": m_ts,
                "paths": m_paths,
                "last_idx": -1,
                "win_x": 40 + side_idx * (int(args.mask_width) + 24),
                "win_y": 40,
                "win_init": False,
            }
        )
        print(f"[Masks:{side_name}] Loaded {len(m_paths)} masks from {mdir}")

    cv2_mod = None
    if mask_streams or args.save_video is not None:
        import cv2 as cv2_mod  # type: ignore

    def _update_mask_windows(sim_t: float) -> None:
        if not mask_streams or cv2_mod is None or args.save_video is not None:
            return
        max_w = max(160, int(args.mask_width))
        for st in mask_streams:
            ts_arr = st["ts"]
            pos = int(np.searchsorted(ts_arr, sim_t))
            if pos <= 0:
                idx = 0
            elif pos >= len(ts_arr):
                idx = len(ts_arr) - 1
            else:
                idx = pos if abs(ts_arr[pos] - sim_t) < abs(sim_t - ts_arr[pos - 1]) else pos - 1

            if idx == st["last_idx"]:
                continue
            st["last_idx"] = idx
            img = cv2_mod.imread(str(st["paths"][idx]), cv2_mod.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if w != max_w:
                new_h = max(1, int(round(h * (max_w / float(w)))))
                img = cv2_mod.resize(img, (max_w, new_h), interpolation=cv2_mod.INTER_AREA if w > max_w else cv2_mod.INTER_NEAREST)
            label = f"{st['title']} | t={ts_arr[idx] - t0:.2f}s | {idx + 1}/{len(ts_arr)}"
            cv2_mod.rectangle(img, (6, 6), (min(img.shape[1] - 6, 420), 34), (15, 15, 15), -1)
            cv2_mod.putText(img, label, (12, 26), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.55, (80, 240, 120), 1, cv2_mod.LINE_AA)
            cv2_mod.imshow(st["title"], img)
            if not st["win_init"]:
                cv2_mod.moveWindow(st["title"], st["win_x"], st["win_y"])
                st["win_init"] = True

    path_lines = o3d.geometry.LineSet()
    path_lines.points = o3d.utility.Vector3dVector(poses_xyz + np.array([0.0, 0.0, 0.08]))
    if len(poses_xyz) > 1:
        segs = np.column_stack((np.arange(len(poses_xyz) - 1), np.arange(1, len(poses_xyz))))
        path_lines.lines = o3d.utility.Vector2iVector(segs)
        path_lines.paint_uniform_color([0.0, 0.85, 1.0])

    state = {
        "sim_t": t0,
        "playing": True,
        "speed": float(args.speed),
        "cam_mode": "follow_3p" if args.follow else "free",
        "last_wall": time.perf_counter(),
        "cur_pos": poses_xyz[0].copy(),
        "cur_yaw": float(yaws[0]),
    }

    win_w, win_h = 1440, 900
    mouse_state = {
        "left_down": False,
        "right_down": False,
        "shift_down": False,
        "ctrl_down": False,
        "has_last": False,
        "last_x": 0.0,
        "last_y": 0.0,
        "clean_cam": None,
        "override_cam": None,
    }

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

    def _apply_pose(sim_t: float) -> None:
        pos, yaw, roll, pitch = _pose_at_sim_t(sim_t)
        r = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
        cart_mesh.vertices = o3d.utility.Vector3dVector((base_verts @ r.T) + pos)
        cart_mesh.compute_vertex_normals()
        axes_mesh.vertices = o3d.utility.Vector3dVector((axes_verts @ r.T) + pos)
        state["cur_pos"] = pos
        state["cur_yaw"] = yaw
        _update_mask_windows(sim_t)

    _apply_pose(t0)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="GoCart in LiDAR Space", width=win_w, height=win_h)
    vis.add_geometry(pcd)
    vis.add_geometry(path_lines)
    vis.add_geometry(cart_mesh)
    vis.add_geometry(axes_mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.04, 0.05, 0.07])
    opt.point_size = float(args.point_size)

    vc = vis.get_view_control()
    init_front = np.array([-0.3, -0.3, 0.9], dtype=np.float64)
    init_front /= np.linalg.norm(init_front)
    init_right = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), init_front)
    init_right /= np.linalg.norm(init_right)
    init_up = np.cross(init_front, init_right)
    init_up /= np.linalg.norm(init_up)

    def _apply_camera_mode(set_default_zoom: bool = False) -> None:
        mode = state["cam_mode"]
        pos = state["cur_pos"]
        if mode == "follow_3p":
            yaw = state["cur_yaw"]
            fwd_xy = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
            tilt = math.radians(20.0)
            up_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            front = -math.cos(tilt) * fwd_xy + math.sin(tilt) * up_z
            up = math.sin(tilt) * fwd_xy + math.cos(tilt) * up_z
            vc.set_lookat(pos + 2.5 * fwd_xy + np.array([0.0, 0.0, 0.5], dtype=np.float64))
            vc.set_front(front)
            vc.set_up(up)
            if set_default_zoom:
                vc.set_zoom(0.14)
        elif mode == "top_down":
            vc.set_lookat(pos)
            vc.set_front(np.array([0.0, 0.0, 1.0], dtype=np.float64))
            vc.set_up(np.array([0.0, 1.0, 0.0], dtype=np.float64))
            if set_default_zoom:
                vc.set_zoom(0.22)

    def _reset_camera(v=None) -> None:
        vc.set_lookat(state["cur_pos"])
        vc.set_front(init_front)
        vc.set_up(init_up)
        vc.set_zoom(0.18)

    _reset_camera()
    if state["cam_mode"] != "free":
        _apply_camera_mode(set_default_zoom=True)
    mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()

    x11_mods = _X11ModQuery()

    def _clone_cam(params: o3d.camera.PinholeCameraParameters) -> o3d.camera.PinholeCameraParameters:
        out = o3d.camera.PinholeCameraParameters()
        out.intrinsic = params.intrinsic
        out.extrinsic = params.extrinsic.copy()
        return out

    def _mouse_button_cb(_vis, button: int, action: int, mods: int) -> bool:
        pressed = action != 0
        if button == 0:
            mouse_state["left_down"] = pressed
        elif button == 1:
            mouse_state["right_down"] = pressed
        mouse_state["shift_down"] = bool(mods & 1)
        mouse_state["ctrl_down"] = bool(mods & 2)
        return False

    def _mouse_move_cb(v, x: float, y: float) -> bool:
        if not mouse_state["has_last"]:
            mouse_state["has_last"] = True
            mouse_state["last_x"] = x
            mouse_state["last_y"] = y
            return False
        prev_x, prev_y = mouse_state["last_x"], mouse_state["last_y"]
        dx = x - prev_x
        dy = y - prev_y
        mouse_state["last_x"] = x
        mouse_state["last_y"] = y
        if dx == 0.0 and dy == 0.0:
            return False

        live_mods = x11_mods.query()
        if live_mods is not None:
            mouse_state["shift_down"], mouse_state["ctrl_down"] = live_mods

        # Implement exact pcl_viewer (vtkInteractorStyleTrackballCamera) controls:
        # - Left-drag (no modifiers): Orbit (handled natively by Open3D)
        # - Middle-drag: Pan (handled natively by Open3D)
        # - Shift + Left-drag: Pan (override Open3D's Shift action cleanly after poll_events)
        # - Ctrl + Left-drag: Spin/Roll around screen center (override Open3D's Ctrl action)
        # - Right-drag: Zoom In/Out (drag up = zoom in, drag down = zoom out)
        if mouse_state["left_down"] and (mouse_state["shift_down"] or mouse_state["ctrl_down"]):
            base_cam = mouse_state["override_cam"] or mouse_state["clean_cam"]
            if base_cam is None:
                base_cam = vc.convert_to_pinhole_camera_parameters()

            if mouse_state["shift_down"] and not mouse_state["ctrl_down"]:
                vc.convert_from_pinhole_camera_parameters(base_cam, allow_arbitrary=True)
                vc.translate(dx, dy)
                mouse_state["override_cam"] = vc.convert_to_pinhole_camera_parameters()
            elif mouse_state["ctrl_down"]:
                cx, cy = 0.5 * win_w, 0.5 * win_h
                r_cur = math.hypot(x - cx, y - cy)
                r_prev = math.hypot(prev_x - cx, prev_y - cy)
                if r_cur > 10.0 and r_prev > 10.0:
                    a_cur = math.atan2(-(y - cy), x - cx)
                    a_prev = math.atan2(-(prev_y - cy), prev_x - cx)
                    theta = math.atan2(math.sin(a_cur - a_prev), math.cos(a_cur - a_prev))
                else:
                    theta = -dx * 0.005
                c, s = math.cos(theta), math.sin(theta)
                rz = np.array([[c, s, 0.0, 0.0], [-s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
                rolled = _clone_cam(base_cam)
                rolled.extrinsic = rz @ rolled.extrinsic
                mouse_state["override_cam"] = rolled
        elif mouse_state["right_down"]:
            vc.scale(dy * 0.08)
        return False

    def _mouse_scroll_cb(v, _x: float, y: float) -> bool:
        # pcl_viewer scroll: Up (y > 0) = Zoom IN, Down (y < 0) = Zoom OUT.
        # Open3D runs scale(+y) after this callback, so scale(-2*y) yields net scale(-y).
        if y != 0.0:
            v.get_view_control().scale(-2.0 * y)
        return False

    vis.register_mouse_button_callback(_mouse_button_cb)
    vis.register_mouse_move_callback(_mouse_move_cb)
    vis.register_mouse_scroll_callback(_mouse_scroll_cb)

    def _toggle_play(_vis):
        state["playing"] = not state["playing"]
        state["last_wall"] = time.perf_counter()
        print(f"\n[Player] {'Playing' if state['playing'] else 'Paused'} at t={state['sim_t'] - t0:.2f}s")
        return False

    def _step(delta_s: float):
        def _cb(v):
            state["playing"] = False
            state["sim_t"] = float(np.clip(state["sim_t"] + delta_s, t0, t_end))
            _apply_pose(state["sim_t"])
            v.update_geometry(cart_mesh)
            v.update_geometry(axes_mesh)
            if state["cam_mode"] != "free":
                _apply_camera_mode(set_default_zoom=False)
                mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()
            return False

        return _cb

    def _restart(v):
        state["sim_t"] = t0
        _apply_pose(t0)
        v.update_geometry(cart_mesh)
        v.update_geometry(axes_mesh)
        if state["cam_mode"] != "free":
            _apply_camera_mode(set_default_zoom=False)
            mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()
        return False

    def _reset_cam_cb(_vis):
        state["cam_mode"] = "free"
        mouse_state["override_cam"] = None
        _reset_camera()
        mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()
        print("\n[Player] Camera mode: FREE")
        return False

    def _toggle_follow_3p(_vis):
        state["cam_mode"] = "free" if state["cam_mode"] == "follow_3p" else "follow_3p"
        if state["cam_mode"] == "follow_3p":
            mouse_state["override_cam"] = None
            _apply_camera_mode(set_default_zoom=True)
            mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()
        print(f"\n[Player] Camera mode: {'3RD-PERSON FOLLOW' if state['cam_mode'] == 'follow_3p' else 'FREE'}")
        return False

    def _toggle_top_down(_vis):
        state["cam_mode"] = "free" if state["cam_mode"] == "top_down" else "top_down"
        if state["cam_mode"] == "top_down":
            mouse_state["override_cam"] = None
            _apply_camera_mode(set_default_zoom=True)
            mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()
        print(f"\n[Player] Camera mode: {'TOP-DOWN' if state['cam_mode'] == 'top_down' else 'FREE'}")
        return False

    def _scale_speed(factor: float):
        def _cb(_vis):
            state["speed"] = float(np.clip(state["speed"] * factor, 0.1, 100.0))
            print(f"\n[Player] Speed: {state['speed']:.2f}x")
            return False

        return _cb

    vis.register_key_callback(ord(" "), _toggle_play)
    vis.register_key_callback(ord("P"), _toggle_play)
    vis.register_key_callback(ord("R"), _restart)
    vis.register_key_callback(ord("C"), _reset_cam_cb)
    vis.register_key_callback(ord("F"), _toggle_follow_3p)
    vis.register_key_callback(ord("T"), _toggle_top_down)
    vis.register_key_callback(ord("["), _step(-1.0))
    vis.register_key_callback(ord("]"), _step(1.0))
    vis.register_key_callback(263, _step(-sample_dt))  # Left arrow
    vis.register_key_callback(262, _step(sample_dt))   # Right arrow
    vis.register_key_callback(ord("="), _scale_speed(1.5))
    vis.register_key_callback(ord("-"), _scale_speed(1.0 / 1.5))

    video_writer = None
    if args.save_video is not None:
        import cv2

        vid_path = args.save_video.expanduser().resolve()
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if vid_path.suffix.lower() == ".mp4" else "XVID"))
        video_writer = cv2.VideoWriter(str(vid_path), fourcc, float(args.fps), (win_w, win_h))
        print(f"[Video] Recording to {vid_path} (speed={state['speed']:.2f}x)...")

    print(
        "[Player] pcl_viewer-style Controls:\n"
        "  Left-drag: Orbit | Shift+Left-drag or Middle-drag: Pan | Ctrl+Left-drag: Roll/Spin\n"
        "  Scroll Up/Down or Right-drag Up/Down: Zoom In/Out\n"
        "  Space/P: Play/Pause | F: 3rd-Person Follow | T: Top-Down | Left/Right: Step | [/]: Jump 1s | +/-: Speed | R: Restart | C: Free/Reset Camera | Q/Esc: Quit"
    )
    print(f"[Player] Duration: {duration:.1f}s | Speed: {state['speed']:.2f}x")

    last_print = 0.0
    try:
        while vis.poll_events():
            if mouse_state["override_cam"] is not None:
                vc.convert_from_pinhole_camera_parameters(mouse_state["override_cam"], allow_arbitrary=True)
                mouse_state["override_cam"] = None
            mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()

            now = time.perf_counter()
            wall_dt = min(now - state["last_wall"], 1.0)
            state["last_wall"] = now

            if state["playing"]:
                if video_writer is not None:
                    next_t = state["sim_t"] + (1.0 / max(args.fps, 1.0)) * state["speed"]
                else:
                    next_t = state["sim_t"] + wall_dt * state["speed"]

                finished = False
                if next_t >= t_end:
                    if args.loop and video_writer is None:
                        next_t = t0
                    else:
                        next_t = t_end
                        state["playing"] = False
                        finished = True

                if next_t != state["sim_t"]:
                    state["sim_t"] = next_t
                    _apply_pose(state["sim_t"])
                    vis.update_geometry(cart_mesh)
                    vis.update_geometry(axes_mesh)
                    if state["cam_mode"] != "free":
                        _apply_camera_mode(set_default_zoom=False)
                        mouse_state["clean_cam"] = vc.convert_to_pinhole_camera_parameters()

                    if now - last_print >= 0.5 or finished:
                        last_print = now
                        p = state["cur_pos"]
                        print(
                            f"\rt={state['sim_t'] - t0:6.2f}s / {duration:6.2f}s ({state['speed']:.2f}x) | "
                            f"E={p[0]:7.2f}m N={p[1]:7.2f}m Z={p[2]:5.2f}m",
                            end="",
                            flush=True,
                        )

                if finished and video_writer is not None:
                    vis.update_renderer()
                    import cv2

                    buf = vis.capture_screen_float_buffer(do_render=False)
                    frame_rgb = np.clip(np.asarray(buf) * 255.0, 0, 255).astype(np.uint8)
                    video_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                    break

            vis.update_renderer()
            if mask_streams and cv2_mod is not None and args.save_video is None:
                key_cv = cv2_mod.waitKey(1) & 0xFF
                if key_cv in (ord(" "), ord("p"), ord("P")):
                    _toggle_play(vis)
                elif key_cv in (ord("f"), ord("F")):
                    _toggle_follow_3p(vis)
                elif key_cv in (ord("t"), ord("T")):
                    _toggle_top_down(vis)
                elif key_cv in (ord("r"), ord("R")):
                    _restart(vis)
                elif key_cv in (ord("c"), ord("C")):
                    _reset_cam_cb(vis)
                elif key_cv in (ord("="), ord("+")):
                    _scale_speed(1.5)(vis)
                elif key_cv == ord("-"):
                    _scale_speed(1.0 / 1.5)(vis)
                elif key_cv in (ord("q"), ord("Q"), 27):
                    break

            if video_writer is not None:
                import cv2

                buf = vis.capture_screen_float_buffer(do_render=False)
                frame_rgb = np.clip(np.asarray(buf) * 255.0, 0, 255).astype(np.uint8)
                video_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

            time.sleep(0.005)
    finally:
        print()
        if video_writer is not None:
            video_writer.release()
        if mask_streams and cv2_mod is not None:
            cv2_mod.destroyAllWindows()
        x11_mods.close()
        vis.destroy_window()


if __name__ == "__main__":
    main()
