#!/usr/bin/env python3
"""Interactive 3D test player: visualize the gocart moving by timestamp inside the LiDAR point cloud."""

from __future__ import annotations

import argparse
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


def _height_colormap(z_vals: np.ndarray) -> np.ndarray:
    """Map Z values (m) to RGB [0, 1] using a clean elevation gradient."""
    z_lo = float(np.percentile(z_vals, 2))
    z_hi = max(z_lo + 1.0, float(np.percentile(z_vals, 98)))
    t = np.clip((z_vals - z_lo) / (z_hi - z_lo), 0.0, 1.0)
    # Dark slate ground -> cyan -> yellow -> warm orange/red roofs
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
        # Check if file had real per-point RGB or defaulted to uniform white
        has_color = not (np.all(rgb_u8 == rgb_u8[0]))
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

    # Main chassis deck
    chassis = o3d.geometry.TriangleMesh.create_box(1.50, 0.90, 0.22)
    chassis.translate([-0.75, -0.45, 0.14])
    chassis.paint_uniform_color([0.98, 0.45, 0.10])
    parts.append(chassis)

    # Front nose / heading pointer
    nose = o3d.geometry.TriangleMesh.create_cone(radius=0.22, height=0.55)
    nose.rotate(rot_y(math.pi / 2.0), center=(0.0, 0.0, 0.0))
    nose.translate([0.75, 0.0, 0.25])
    nose.paint_uniform_color([0.10, 0.90, 0.95])
    parts.append(nose)

    # Sensor mast / LiDAR puck on top
    mast = o3d.geometry.TriangleMesh.create_cylinder(radius=0.08, height=0.35)
    mast.translate([0.0, 0.0, 0.50])
    mast.paint_uniform_color([0.20, 0.70, 1.00])
    parts.append(mast)

    # 4 wheels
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

    # Estimate local ground Z from the point cloud near each pose so gocart rides on the road
    from scipy.spatial import cKDTree  # type: ignore

    xy_tree = cKDTree(pcd_xyz[:, :2])

    for i, t in enumerate(timestamps):
        e, n, yaw, roll, pitch = traj.pose_at(float(t))
        if not use_dyn_attitude:
            roll, pitch = 0.0, 0.0
        cy, sy = math.cos(yaw), math.sin(yaw)
        base_e = e - (cy * gps_xy[0] - sy * gps_xy[1])
        base_n = n - (sy * gps_xy[0] + cy * gps_xy[1])

        idxs = xy_tree.query_ball_point([base_e, base_n], r=1.5)
        if len(idxs) >= 5:
            z_g = float(np.percentile(pcd_xyz[idxs, 2], 15))
        else:
            _, nearest_i = xy_tree.query([base_e, base_n], k=1)
            z_g = float(pcd_xyz[int(nearest_i), 2]) if 0 <= int(nearest_i) < len(pcd_xyz) else 0.0

        poses_xyz[i] = [base_e, base_n, z_g + z_offset]
        yaws[i] = yaw
        rolls[i] = roll
        pitches[i] = pitch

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
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 2.0 = 2x real-time).")
    ap.add_argument("--fps", type=float, default=20.0, help="Animation sample rate in frames per second.")
    ap.add_argument("--point-size", type=float, default=2.0, help="Rendered point size in pixels.")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Extra vertical offset (m) for gocart model above road surface.")
    ap.add_argument("--follow", action="store_true", help="Follow the gocart with the 3D camera.")
    ap.add_argument("--loop", action="store_true", help="Loop playback automatically when reaching the end.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Ignore IMU roll/pitch tilt when orienting the gocart.")
    ap.add_argument("--save-video", type=Path, default=None, help="Optional .mp4/.avi path to record the animation.")
    args = ap.parse_args()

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

    pcd_xyz = np.asarray(pcd.points, dtype=np.float64)
    sample_dt = max(1.0 / max(args.fps, 1.0), 0.01)
    timestamps, poses_xyz, yaws, rolls, pitches = _sample_trajectory(
        traj,
        rig,
        pcd_xyz,
        dt=sample_dt,
        z_offset=args.z_offset,
        use_dyn_attitude=not args.no_dyn_attitude,
    )

    cart_mesh, base_verts = _create_gocart_mesh()
    axes_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.2)
    axes_verts = np.asarray(axes_mesh.vertices, dtype=np.float64).copy()

    # Full trajectory path line in cyan
    path_lines = o3d.geometry.LineSet()
    path_lines.points = o3d.utility.Vector3dVector(poses_xyz + np.array([0.0, 0.0, 0.08]))
    if len(poses_xyz) > 1:
        segs = np.column_stack((np.arange(len(poses_xyz) - 1), np.arange(1, len(poses_xyz))))
        path_lines.lines = o3d.utility.Vector2iVector(segs)
        path_lines.paint_uniform_color([0.0, 0.85, 1.0])

    state = {
        "idx": 0,
        "playing": True,
        "speed": max(float(args.speed), 0.1),
        "follow": bool(args.follow),
        "quit": False,
        "last_wall": time.perf_counter(),
        "accum_t": 0.0,
    }

    def _apply_pose(frame_idx: int) -> None:
        pos = poses_xyz[frame_idx]
        r = rot_z(float(yaws[frame_idx])) @ rot_y(float(pitches[frame_idx])) @ rot_x(float(rolls[frame_idx]))
        cart_mesh.vertices = o3d.utility.Vector3dVector((base_verts @ r.T) + pos)
        cart_mesh.compute_vertex_normals()
        axes_mesh.vertices = o3d.utility.Vector3dVector((axes_verts @ r.T) + pos)

    _apply_pose(0)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="GoCart in LiDAR Space", width=1440, height=900)
    vis.add_geometry(pcd)
    vis.add_geometry(path_lines)
    vis.add_geometry(cart_mesh)
    vis.add_geometry(axes_mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.04, 0.05, 0.07])
    opt.point_size = float(args.point_size)

    def _toggle_play(_vis):
        state["playing"] = not state["playing"]
        state["last_wall"] = time.perf_counter()
        print(f"[Player] {'Playing' if state['playing'] else 'Paused'} at t={timestamps[state['idx']]:.2f}s")
        return False

    def _step(delta: int):
        def _cb(_vis):
            state["playing"] = False
            state["idx"] = int(np.clip(state["idx"] + delta, 0, len(timestamps) - 1))
            _apply_pose(state["idx"])
            _vis.update_geometry(cart_mesh)
            _vis.update_geometry(axes_mesh)
            return False

        return _cb

    def _restart(_vis):
        state["idx"] = 0
        state["accum_t"] = 0.0
        _apply_pose(0)
        _vis.update_geometry(cart_mesh)
        _vis.update_geometry(axes_mesh)
        return False

    def _toggle_follow(_vis):
        state["follow"] = not state["follow"]
        print(f"[Player] Follow camera: {'ON' if state['follow'] else 'OFF'}")
        return False

    def _scale_speed(factor: float):
        def _cb(_vis):
            state["speed"] = float(np.clip(state["speed"] * factor, 0.1, 32.0))
            print(f"[Player] Speed: {state['speed']:.2f}x")
            return False

        return _cb

    vis.register_key_callback(ord(" "), _toggle_play)
    vis.register_key_callback(ord("R"), _restart)
    vis.register_key_callback(ord("F"), _toggle_follow)
    vis.register_key_callback(ord("["), _step(-max(1, int(round(1.0 / sample_dt)))))
    vis.register_key_callback(ord("]"), _step(max(1, int(round(1.0 / sample_dt)))))
    vis.register_key_callback(263, _step(-1))  # Left arrow
    vis.register_key_callback(262, _step(1))   # Right arrow
    vis.register_key_callback(ord("="), _scale_speed(1.5))
    vis.register_key_callback(ord("-"), _scale_speed(1.0 / 1.5))

    # Set an initial tilted top-down view framing the start of the path
    vc = vis.get_view_control()
    center0 = poses_xyz[0]
    vc.set_lookat(center0)
    vc.set_front([-0.3, -0.3, 0.9])
    vc.set_up([0.0, 1.0, 0.0])
    vc.set_zoom(0.18)

    video_writer = None
    if args.save_video is not None:
        import cv2

        vid_path = args.save_video.expanduser().resolve()
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if vid_path.suffix.lower() == ".mp4" else "XVID"))
        video_writer = cv2.VideoWriter(str(vid_path), fourcc, float(args.fps), (1440, 900))
        print(f"[Video] Recording to {vid_path}...")

    print(
        "[Player] Controls: Space=Play/Pause | Left/Right=Step 1 frame | [/]=Jump 1s | "
        "+/-=Speed | F=Follow camera | R=Restart | Q/Esc=Quit"
    )
    print(f"[Player] Duration: {timestamps[-1] - timestamps[0]:.1f}s ({len(timestamps)} frames @ {args.fps:.0f} Hz)")

    t0 = timestamps[0]
    last_print = 0.0
    try:
        while vis.poll_events():
            now = time.perf_counter()
            wall_dt = min(now - state["last_wall"], 0.25)
            state["last_wall"] = now

            if state["playing"]:
                if video_writer is not None:
                    # Step deterministically 1 frame per render when exporting video
                    next_idx = state["idx"] + 1
                else:
                    state["accum_t"] += wall_dt * state["speed"]
                    steps = int(state["accum_t"] / sample_dt)
                    if steps > 0:
                        state["accum_t"] -= steps * sample_dt
                        next_idx = state["idx"] + steps
                    else:
                        next_idx = state["idx"]

                if next_idx >= len(timestamps):
                    if args.loop and video_writer is None:
                        next_idx = 0
                    else:
                        next_idx = len(timestamps) - 1
                        state["playing"] = False
                        if video_writer is not None:
                            _apply_pose(next_idx)
                            vis.update_geometry(cart_mesh)
                            vis.update_geometry(axes_mesh)
                            vis.update_renderer()
                            break

                if next_idx != state["idx"]:
                    state["idx"] = next_idx
                    _apply_pose(state["idx"])
                    vis.update_geometry(cart_mesh)
                    vis.update_geometry(axes_mesh)
                    if state["follow"]:
                        vc.set_lookat(poses_xyz[state["idx"]])

                    if now - last_print >= 0.5:
                        last_print = now
                        p = poses_xyz[state["idx"]]
                        print(
                            f"\rt={timestamps[state['idx']] - t0:6.2f}s / {timestamps[-1] - t0:6.2f}s | "
                            f"E={p[0]:7.2f}m N={p[1]:7.2f}m Z={p[2]:5.2f}m yaw={math.degrees(yaws[state['idx']]):6.1f}deg",
                            end="",
                            flush=True,
                        )

            vis.update_renderer()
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
        vis.destroy_window()


if __name__ == "__main__":
    main()
