"""High-level orchestration pipelines combining I/O adapters with pure core algorithms."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .fusion import FusedTrajectory
from .io import (
    PointCloudStreamWriter,
    build_sensor_rig_from_tf,
    build_sensor_rig_from_urdf,
    find_sensor_csv,
    list_mask_files,
    load_gps_csv,
    load_imu_csv,
    load_pcd_xyzi,
    parse_timestamp_s,
    read_grayscale_mask,
    write_image,
    write_json,
)
from .ipm import IPMGridAccumulator, clean_road_map_uniform_width, stylize_green_black
from .lidar import (
    LidarGridAccumulator,
    colorize_ground_points,
    create_aligned_overlay,
    estimate_local_ground_z,
    extract_drivable_mask_from_ipm,
    fit_local_ground_plane,
    level_points_to_enu,
    remap_raster_to_grid,
    transform_scan_to_level,
    voxel_downsample_labeled,
)
from .types import CameraConfig, GeoGridSpec, SensorRig


@dataclass(frozen=True)
class CameraMaskInput:
    """Pairs a resolved CameraConfig with its timestamped mask directory."""

    name: str
    mask_dir: Path
    config: CameraConfig


def load_sensor_rig(
    *,
    urdf_path: Path | None = None,
    tf_dir: Path | None = None,
    camera_names: tuple[str, ...] = ("left", "right"),
    camera_link: str | None = None,
    stereo_baseline_m: float = 0.0,
    base_height_m: float | None = None,
    default_cam_height_m: float = 0.72,
    require_lidar: bool = True,
) -> SensorRig:
    """Resolve a rover SensorRig from a URDF file (preferred) or legacy TF CSV directory."""
    if urdf_path is not None:
        return build_sensor_rig_from_urdf(
            urdf_path,
            camera_names=camera_names,
            camera_link=camera_link,
            stereo_baseline_m=stereo_baseline_m,
            base_height_m=base_height_m,
            default_cam_height_m=default_cam_height_m,
            require_lidar=require_lidar,
        )
    if tf_dir is not None and tf_dir.is_dir():
        return build_sensor_rig_from_tf(
            tf_dir,
            camera_names=camera_names,
            default_cam_height_m=default_cam_height_m,
        )
    raise ValueError("Provide either --urdf <path/to/rover.urdf> or a valid tf/ directory.")


def load_fused_trajectory(
    data_dir: Path,
    rig: SensorRig | None = None,
    min_course_speed: float = 0.65,
) -> FusedTrajectory:
    """Load GPS and IMU CSVs (data.csv or gps.csv/imu.csv) from data_dir and fuse into ENU."""
    gps_path = find_sensor_csv(data_dir / "gps", ("data.csv", "gps.csv"))
    imu_path = find_sensor_csv(data_dir / "imu", ("data.csv", "imu.csv"))
    gps_data = load_gps_csv(gps_path)
    imu_data = load_imu_csv(imu_path)
    r_base_imu = rig.T_base_imu.R if rig is not None else None
    return FusedTrajectory.from_arrays(
        gps_data=gps_data,
        imu_data=imu_data,
        min_course_speed=min_course_speed,
        r_base_imu=r_base_imu,
    )


def build_ipm_road_map(
    cameras: Sequence[CameraMaskInput],
    traj: FusedTrajectory,
    output_dir: Path,
    *,
    output_name: str = "ipm_road_map_green.png",
    cleaned_name: str = "cleaned_map.png",
    meta_name: str = "ipm_road_map_metadata.json",
    resolution: float = 0.05,
    fwd_min: float = 1.8,
    fwd_max: float = 13.5,
    lat: float = 11.0,
    prob_threshold: float = 0.40,
    min_mask_frac: float = 0.12,
    close_m: float = 2.0,
    use_dyn_attitude: bool = True,
    max_frames: int | None = None,
    debug_dir: Path | None = None,
) -> tuple[Path, Path, dict]:
    """Project timestamped masks from one or more cameras via IPM and save green-on-black map."""
    if not cameras:
        raise ValueError("At least one CameraMaskInput must be provided.")
    output_dir.mkdir(parents=True, exist_ok=True)

    margin = fwd_max + 5.0
    acc = IPMGridAccumulator(
        east_min=float(traj.east.min() - margin),
        east_max=float(traj.east.max() + margin),
        north_min=float(traj.north.min() - margin),
        north_max=float(traj.north.max() + margin),
        resolution=resolution,
    )

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))

    total_used = 0
    total_frames = 0
    total_skipped_empty = 0
    per_camera_stats: dict[str, dict] = {}
    tracks_by_cam: dict[str, list[tuple[int, int]]] = {}

    for cam in cameras:
        cfg = cam.config
        masks = list_mask_files(cam.mask_dir, max_frames=max_frames)
        cam_used = 0
        cam_skipped_empty = 0
        cam_track: list[tuple[int, int]] = []

        for idx, mpath in enumerate(masks):
            t = parse_timestamp_s(mpath)
            if t < t_start or t > t_end:
                continue
            mask = read_grayscale_mask(mpath, cfg.width, cfg.height)
            if mask is None:
                continue
            if float((mask >= 127).mean()) < min_mask_frac:
                cam_skipped_empty += 1
                continue

            pose = traj.pose_at(t)
            cam_rc = acc.add_observation(
                mask_u8=mask,
                pose=pose,
                cfg=cfg,
                fwd_min=fwd_min,
                fwd_max=fwd_max,
                lat_half=lat,
                use_dyn_attitude=use_dyn_attitude,
            )
            cam_track.append(cam_rc)
            cam_used += 1
            if (idx + 1) % 300 == 0:
                print(f"[IPM:{cam.name}] Processed {idx + 1}/{len(masks)} masks...")

        total_used += cam_used
        total_frames += len(masks)
        total_skipped_empty += cam_skipped_empty
        tracks_by_cam[cam.name] = cam_track
        per_camera_stats[cam.name] = {
            "mask_dir": str(cam.mask_dir),
            "frames_used": cam_used,
            "frames_total": len(masks),
            "frames_skipped_empty": cam_skipped_empty,
            "intrinsics": {"width": cfg.width, "height": cfg.height, "fx": cfg.fx, "fy": cfg.fy, "cx": cfg.cx, "cy": cfg.cy},
            "extrinsics": {
                "height_above_ground_m": cfg.height_above_ground,
                "gps_to_cam_fwd_m": cfg.gps_to_cam_fwd,
                "gps_to_cam_left_m": cfg.gps_to_cam_left,
                "horizontal_yaw_deg": round(math.degrees(cfg.extrinsics.horizontal_yaw_in_base()), 3),
                "pitch_offset_deg": cfg.pitch_deg,
                "yaw_offset_deg": cfg.yaw_deg,
                "roll_offset_deg": cfg.roll_deg,
            },
        }
        print(f"[IPM:{cam.name}] Used {cam_used}/{len(masks)} masks (skipped {cam_skipped_empty}).")

    if total_used == 0:
        raise RuntimeError("No masks overlapped GPS/IMU time coverage across any camera.")

    prob_crop, seen_crop, r0, c0 = acc.crop_observed(pad_px=20)
    pad_out = 80
    green_map = stylize_green_black(
        prob_crop,
        seen_crop,
        prob_threshold=prob_threshold,
        close_m=close_m,
        padding_px=pad_out,
        resolution_m=resolution,
    )

    out_path = output_dir / output_name
    write_image(out_path, green_map)

    cleaned_map, avg_width_px = clean_road_map_uniform_width(green_map)
    cleaned_path = output_dir / cleaned_name
    write_image(cleaned_path, cleaned_map)
    avg_width_m = avg_width_px * resolution

    grid_spec = acc.grid_spec_for_crop(
        r0=r0,
        c0=c0,
        pad_out=pad_out,
        height_px=int(green_map.shape[0]),
        width_px=int(green_map.shape[1]),
    )

    meta = {
        "output_image": str(out_path),
        "cleaned_map": str(cleaned_path),
        "average_road_width_m": round(avg_width_m, 4),
        "average_road_width_px": round(avg_width_px, 2),
        "width_px": grid_spec.width_px,
        "height_px": grid_spec.height_px,
        "resolution_m_per_px": grid_spec.resolution_m_per_px,
        "frames_used": total_used,
        "frames_total": total_frames,
        "frames_skipped_empty": total_skipped_empty,
        "origin_lla": list(traj.ref_lla),
        "east_min_m": grid_spec.east_min_m,
        "north_max_m": grid_spec.north_max_m,
        "cameras": per_camera_stats,
        "gyro_bias_deg_per_s": round(math.degrees(traj.gyro_bias_rad_s), 5),
        "heading_course_rmse_deg": round(traj.heading_rmse_deg, 3),
    }
    meta_path = output_dir / meta_name
    write_json(meta_path, meta)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        write_image(debug_dir / "ipm_prob.png", np.clip(prob_crop * 255.0, 0, 255).astype(np.uint8))
        overlay = green_map.copy()
        track_colors = [(255, 255, 255), (0, 220, 255), (255, 180, 0), (255, 100, 255)]
        for i, (_, cam_track_rc) in enumerate(tracks_by_cam.items()):
            if len(cam_track_rc) <= 1:
                continue
            pts = np.array([[c - c0 + pad_out, r - r0 + pad_out] for r, c in cam_track_rc], dtype=np.int32)
            cv2.polylines(overlay, [pts], False, track_colors[i % len(track_colors)], 2, cv2.LINE_AA)
            cv2.circle(overlay, tuple(pts[0]), 7, (255, 160, 0), -1)
            cv2.circle(overlay, tuple(pts[-1]), 7, (0, 80, 255), -1)
        write_image(debug_dir / "ipm_green_with_track.png", overlay)

    print(
        f"[IPM] Done: {total_used}/{total_frames} frames across {len(cameras)} camera(s) "
        f"-> {out_path} ({grid_spec.width_px}x{grid_spec.height_px})"
    )
    print(
        f"[IPM] Cleaned uniform-width map (avg width={avg_width_m:.2f} m / {avg_width_px:.1f} px) "
        f"-> {cleaned_path}"
    )
    return out_path, meta_path, meta


def load_ipm_raster_and_grid(ipm_map_path: Path, ipm_meta_path: Path) -> tuple[np.ndarray, GeoGridSpec]:
    """Load green IPM raster and its ENU GeoGridSpec."""
    ipm_bgr = cv2.imread(str(ipm_map_path), cv2.IMREAD_COLOR)
    if ipm_bgr is None:
        raise FileNotFoundError(f"Could not read IPM map: {ipm_map_path}")
    if not ipm_meta_path.is_file():
        raise FileNotFoundError(f"Could not read IPM metadata: {ipm_meta_path}")
    meta = json.loads(ipm_meta_path.read_text(encoding="utf-8"))
    spec = GeoGridSpec(
        east_min_m=float(meta["east_min_m"]),
        north_max_m=float(meta["north_max_m"]),
        resolution_m_per_px=float(meta["resolution_m_per_px"]),
        height_px=int(ipm_bgr.shape[0]),
        width_px=int(ipm_bgr.shape[1]),
    )
    return ipm_bgr, spec


def build_lidar_and_overlay(
    lidar_dir: Path,
    rig: SensorRig,
    traj: FusedTrajectory,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_dir: Path,
    *,
    resolution: float = 0.05,
    min_range: float = 1.5,
    max_range: float = 35.0,
    stride: int = 1,
    max_scans: int | None = None,
    use_dyn_attitude: bool = True,
) -> tuple[Path, Path, Path, dict]:
    """Aggregate LiDAR scans in ENU, render top-down map, and overlay aligned IPM road map."""
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    pcds = sorted(lidar_dir.glob("*.pcd"))[::stride]
    if max_scans is not None:
        pcds = pcds[:max_scans]
    if not pcds:
        raise FileNotFoundError(f"No .pcd files found in {lidar_dir}")

    margin = max_range + 2.0
    acc = LidarGridAccumulator(
        east_min=float(traj.east.min() - margin),
        east_max=float(traj.east.max() + margin),
        north_min=float(traj.north.min() - margin),
        north_max=float(traj.north.max() + margin),
        resolution=resolution,
    )

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
    min_r2 = min_range ** 2
    max_r2 = max_range ** 2
    used = total_pts = 0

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
        ground_z = estimate_local_ground_z(pts_level)
        z_rel = pts_level[:, 2] - ground_z

        r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
        keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= -0.5) & (z_rel <= 8.0)
        if not np.any(keep):
            continue

        we, wn = level_points_to_enu(pts_level[keep], e, n, yaw)
        added = acc.add_scan(we, wn, z_rel[keep], pts_xyzi[keep, 3])
        if added == 0:
            continue

        used += 1
        total_pts += added
        if (idx + 1) % 300 == 0:
            print(f"[LiDAR] Processed {idx + 1}/{len(pcds)} scans ({total_pts:,} points)...")

    if used == 0:
        raise RuntimeError("No LiDAR scans overlapped GPS/IMU timestamps.")

    lidar_bgr, lidar_grid = acc.render_cropped()
    lidar_map_path = output_dir / "lidar_topdown_map.png"
    write_image(lidar_map_path, lidar_bgr)

    ipm_bgr, ipm_grid = load_ipm_raster_and_grid(ipm_map_path, ipm_meta_path)
    aligned_ipm = remap_raster_to_grid(ipm_bgr, ipm_grid, lidar_grid)
    overlay_bgr = create_aligned_overlay(lidar_bgr, aligned_ipm)
    overlay_path = output_dir / "lidar_ipm_overlay.png"
    write_image(overlay_path, overlay_bgr)

    meta = {
        "lidar_topdown_map": str(lidar_map_path),
        "lidar_ipm_overlay": str(overlay_path),
        "width_px": lidar_grid.width_px,
        "height_px": lidar_grid.height_px,
        "resolution_m_per_px": lidar_grid.resolution_m_per_px,
        "scans_used": used,
        "scans_total": len(pcds),
        "points_accumulated": total_pts,
        "origin_lla": list(traj.ref_lla),
        "east_min_m": lidar_grid.east_min_m,
        "north_max_m": lidar_grid.north_max_m,
    }
    meta_path = output_dir / "lidar_topdown_metadata.json"
    write_json(meta_path, meta)

    print(
        f"[LiDAR] Done: {used}/{len(pcds)} scans ({total_pts:,} points) -> "
        f"{lidar_map_path.name} & {overlay_path.name} ({lidar_grid.width_px}x{lidar_grid.height_px})"
    )
    return lidar_map_path, overlay_path, meta_path, meta


def segment_and_stitch_pointclouds(
    lidar_dir: Path,
    rig: SensorRig,
    traj: FusedTrajectory,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_path: Path,
    *,
    ground_only_path: Path | None = None,
    per_scan_dir: Path | None = None,
    min_range: float = 1.5,
    max_range: float = 35.0,
    z_min: float = -0.5,
    z_max: float = 8.0,
    ground_z_min: float = -0.5,
    ground_z_max: float = 0.30,
    road_alpha_threshold: float = 0.5,
    ground_label: int = 1,
    stride: int = 1,
    max_scans: int | None = None,
    use_dyn_attitude: bool = True,
    voxel_size: float = 0.0,
) -> dict:
    """Segment LiDAR ground plane overlapping the IPM drivable area and stitch into one point cloud."""
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")

    ipm_bgr, ipm_grid = load_ipm_raster_and_grid(ipm_map_path, ipm_meta_path)
    drivable_mask = extract_drivable_mask_from_ipm(ipm_bgr, road_alpha_threshold=road_alpha_threshold)
    ipm_h, ipm_w = drivable_mask.shape

    pcds = sorted(lidar_dir.glob("*.pcd"))[::stride]
    if max_scans is not None:
        pcds = pcds[:max_scans]
    if not pcds:
        raise FileNotFoundError(f"No .pcd files found in {lidar_dir}")

    if per_scan_dir is not None:
        per_scan_dir.mkdir(parents=True, exist_ok=True)

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
    min_r2 = min_range ** 2
    max_r2 = max_range ** 2

    scans_used = 0
    raw_points = 0
    raw_ground_points = 0

    buf_xyz: list[np.ndarray] = []
    buf_int: list[np.ndarray] = []
    buf_lbl: list[np.ndarray] = []
    buf_count = 0
    flush_threshold = 2_000_000
    downsampled_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _flush_voxel_buffer() -> None:
        nonlocal buf_count
        if not buf_xyz:
            return
        vx, vi, vl, _ = voxel_downsample_labeled(
            np.concatenate(buf_xyz, axis=0),
            np.concatenate(buf_int, axis=0),
            np.concatenate(buf_lbl, axis=0),
            voxel_size=voxel_size,
            ground_label=ground_label,
        )
        downsampled_chunks.append((vx, vi, vl))
        buf_xyz.clear()
        buf_int.clear()
        buf_lbl.clear()
        buf_count = 0

    stream_writer = PointCloudStreamWriter(output_path) if voxel_size <= 0.0 else None
    ground_writer = (
        PointCloudStreamWriter(ground_only_path)
        if (ground_only_path is not None and voxel_size <= 0.0)
        else None
    )

    try:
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
            keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= z_min) & (z_rel <= z_max)
            if not np.any(keep):
                continue

            we_f64, wn_f64 = level_points_to_enu(pts_level[keep], e, n, yaw)
            we = we_f64.astype(np.float32)
            wn = wn_f64.astype(np.float32)
            z_keep = z_rel[keep].astype(np.float32)
            inten_keep = pts_xyzi[keep, 3].astype(np.float32)
            xyz_world = np.column_stack((we, wn, z_keep))

            cols = np.rint((we - ipm_grid.east_min_m) / ipm_grid.resolution_m_per_px).astype(np.int64)
            rows = np.rint((ipm_grid.north_max_m - wn) / ipm_grid.resolution_m_per_px).astype(np.int64)
            in_map = (rows >= 0) & (rows < ipm_h) & (cols >= 0) & (cols < ipm_w)

            in_drivable = np.zeros(len(we), dtype=bool)
            if np.any(in_map):
                in_drivable[in_map] = drivable_mask[rows[in_map], cols[in_map]]

            on_ground = (z_keep >= ground_z_min) & (z_keep <= ground_z_max)
            is_ground_plane = on_ground & in_drivable
            labels = np.where(is_ground_plane, ground_label, 0).astype(np.uint32)

            if per_scan_dir is not None or stream_writer is not None:
                rgb = colorize_ground_points(is_ground_plane)

            if per_scan_dir is not None:
                scan_out = per_scan_dir / f"{pcd_path.stem}{output_path.suffix.lower()}"
                with PointCloudStreamWriter(scan_out) as sw:
                    sw.write_chunk(xyz_world, inten_keep, labels, rgb)

            if stream_writer is not None:
                stream_writer.write_chunk(xyz_world, inten_keep, labels, rgb)
                if ground_writer is not None and np.any(is_ground_plane):
                    ground_writer.write_chunk(
                        xyz_world[is_ground_plane],
                        inten_keep[is_ground_plane],
                        labels[is_ground_plane],
                        rgb[is_ground_plane],
                    )
            else:
                buf_xyz.append(xyz_world)
                buf_int.append(inten_keep)
                buf_lbl.append(labels)
                buf_count += len(xyz_world)
                if buf_count >= flush_threshold:
                    _flush_voxel_buffer()

            scans_used += 1
            raw_points += len(xyz_world)
            raw_ground_points += int(is_ground_plane.sum())

            if (idx + 1) % 300 == 0 or (idx + 1) == len(pcds):
                print(
                    f"[Segment] Processed {idx + 1}/{len(pcds)} scans "
                    f"({raw_points:,} pts, {raw_ground_points:,} ground-plane pts)...",
                    flush=True,
                )

        if scans_used == 0 or raw_points == 0:
            raise RuntimeError("No LiDAR points overlapped GPS/IMU timestamps.")

        if voxel_size > 0.0:
            _flush_voxel_buffer()
            final_xyz, final_int, final_lbl, final_rgb = voxel_downsample_labeled(
                np.concatenate([c[0] for c in downsampled_chunks], axis=0),
                np.concatenate([c[1] for c in downsampled_chunks], axis=0),
                np.concatenate([c[2] for c in downsampled_chunks], axis=0),
                voxel_size=voxel_size,
                ground_label=ground_label,
            )
            with PointCloudStreamWriter(output_path) as sw:
                sw.write_chunk(final_xyz, final_int, final_lbl, final_rgb)
                final_total = sw.count

            is_gp_final = final_lbl == ground_label
            final_ground = int(is_gp_final.sum())

            if ground_only_path is not None:
                with PointCloudStreamWriter(ground_only_path) as gw:
                    gw.write_chunk(
                        final_xyz[is_gp_final],
                        final_int[is_gp_final],
                        final_lbl[is_gp_final],
                        final_rgb[is_gp_final],
                    )
        else:
            final_total = stream_writer.close() if stream_writer is not None else raw_points
            final_ground = ground_writer.close() if ground_writer is not None else raw_ground_points
    finally:
        if stream_writer is not None:
            stream_writer.close()
        if ground_writer is not None:
            ground_writer.close()

    meta = {
        "output_point_cloud": str(output_path),
        "ground_only_point_cloud": str(ground_only_path) if ground_only_path else None,
        "per_scan_dir": str(per_scan_dir) if per_scan_dir else None,
        "ipm_map": str(ipm_map_path),
        "ipm_meta": str(ipm_meta_path),
        "scans_used": scans_used,
        "scans_total": len(pcds),
        "total_points": int(final_total),
        "ground_plane_points": int(final_ground),
        "non_ground_points": int(final_total - final_ground),
        "ground_label": int(ground_label),
        "non_ground_label": 0,
        "ground_z_min_m": ground_z_min,
        "ground_z_max_m": ground_z_max,
        "road_alpha_threshold": road_alpha_threshold,
        "voxel_size_m": voxel_size,
        "origin_lla": list(traj.ref_lla),
    }
    meta_out = output_path.with_name(f"{output_path.stem}_metadata.json")
    write_json(meta_out, meta)

    print(
        f"[Segment] Saved stitched cloud: {output_path} "
        f"({final_total:,} total pts, {final_ground:,} ground-plane pts, "
        f"{final_total - final_ground:,} other pts)"
    )
    if ground_only_path is not None:
        print(f"[Segment] Saved ground-plane-only cloud: {ground_only_path} ({final_ground:,} pts)")
    print(f"[Segment] Metadata: {meta_out}")
    return meta
