"""High-level orchestration pipelines combining I/O adapters with pure core algorithms."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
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
    load_labeled_pointcloud,
    load_pcd_xyzi,
    parse_timestamp_s,
    read_grayscale_mask,
    write_image,
    write_json,
)
from .ipm import IPMGridAccumulator, detect_chassis_occlusion_mask, stylize_green_black
from .lidar import (
    LidarGridAccumulator,
    colorize_ground_green_rest_blue,
    colorize_ground_points,
    create_aligned_overlay,
    estimate_local_ground_z,
    extract_drivable_mask_from_ipm,
    fit_local_ground_plane,
    fit_local_ground_plane_with_status,
    level_points_to_enu,
    remap_raster_to_grid,
    segment_ground_ransac_csf,
    statistical_outlier_removal,
    transform_scan_to_level,
    voxel_downsample_labeled,
)
from .geometry import rot_x, rot_y, rot_z
from .types import CameraConfig, CameraExtrinsics, GeoGridSpec, SensorRig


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


def calibrate_camera_heights_from_lidar(
    cameras: Sequence[CameraMaskInput],
    rig: SensorRig,
    traj: FusedTrajectory,
    lidar_dir: Path,
    *,
    max_scans: int = 25,
    use_dyn_attitude: bool = True,
) -> list[CameraMaskInput]:
    """Refine each camera's height_above_ground using LiDAR ground-plane fits when available."""
    if not rig.has_lidar or not lidar_dir.is_dir():
        return list(cameras)

    all_pcds = sorted(lidar_dir.glob("*.pcd"))
    if not all_pcds:
        return list(cameras)

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
    valid_pcds = [p for p in all_pcds if t_start <= parse_timestamp_s(p) <= t_end]
    if not valid_pcds:
        return list(cameras)

    if len(valid_pcds) > max_scans:
        indices = np.linspace(0, len(valid_pcds) - 1, max_scans, dtype=int)
        sampled_pcds = [valid_pcds[int(i)] for i in indices]
    else:
        sampled_pcds = valid_pcds

    fitted_planes: list[tuple[float, float, float, float, float]] = []
    for pcd_path in sampled_pcds:
        pts_xyzi = load_pcd_xyzi(pcd_path)
        if len(pts_xyzi) < 50:
            continue
        ts = parse_timestamp_s(pcd_path)
        _, _, _, dyn_roll, dyn_pitch = traj.pose_at(ts)
        if not use_dyn_attitude:
            dyn_roll, dyn_pitch = 0.0, 0.0
        pts_level = transform_scan_to_level(
            pts_xyzi[:, :3], rig.T_base_lidar, rig.gps_in_base, dyn_roll, dyn_pitch
        )
        a_g, b_g, c_g, ok = fit_local_ground_plane_with_status(pts_level)
        if ok:
            fitted_planes.append((a_g, b_g, c_g, dyn_roll, dyn_pitch))

    if not fitted_planes:
        return list(cameras)

    calibrated: list[CameraMaskInput] = []
    for cam in cameras:
        t_cam_base = rig.camera_transforms.get(cam.name)
        if t_cam_base is None:
            calibrated.append(cam)
            continue

        rel_cam = t_cam_base.t - rig.gps_in_base
        heights: list[float] = []
        for a_g, b_g, c_g, r_att, p_att in fitted_planes:
            cam_level = (rot_y(p_att) @ rot_x(r_att)) @ rel_cam
            z_ground = a_g * float(cam_level[0]) + b_g * float(cam_level[1]) + c_g
            h_est = float(cam_level[2] - z_ground)
            if 0.10 <= h_est <= 3.5:
                heights.append(h_est)

        if not heights:
            calibrated.append(cam)
            continue

        h_lidar = float(np.median(heights))
        old_h = cam.config.height_above_ground
        if abs(h_lidar - old_h) > 0.005:
            print(
                f"[Calibration:{cam.name}] Refined height_above_ground: "
                f"{old_h:.3f} m -> {h_lidar:.3f} m (from {len(heights)} LiDAR ground fits)"
            )
        new_ext = replace(cam.config.extrinsics, height_above_ground=h_lidar)
        new_cfg = replace(cam.config, extrinsics=new_ext)
        calibrated.append(replace(cam, config=new_cfg))

    return calibrated


def _find_sibling_raw_image_dir(mask_dir: Path) -> Path | None:
    """Locate a sibling timestamped color image directory alongside a mask folder."""
    parent = mask_dir.parent
    for name in ("image_rect_color", "image_undistorted", "images", "image", "rgb", "color"):
        cand = parent / name
        if cand.is_dir() and list_mask_files(cand, max_frames=2):
            return cand
    return None


def calibrate_camera_extrinsics_from_lidar(
    cameras: Sequence[CameraMaskInput],
    rig: SensorRig,
    traj: FusedTrajectory,
    lidar_dir: Path,
    *,
    max_scans: int = 18,
) -> list[CameraMaskInput]:
    """Refine each camera's 3D orientation (yaw/pitch/roll) using LiDAR edges and plane-mask consistency.

    Requires raw color images in a sibling folder (e.g. image_rect_color/) alongside each mask_dir.
    When only masks are available, skips cleanly while keeping URDF extrinsics intact.
    """
    if not rig.has_lidar or not lidar_dir.is_dir():
        return list(cameras)

    all_pcds = sorted(lidar_dir.glob("*.pcd"))
    if not all_pcds:
        return list(cameras)
    pcd_ts = np.array([parse_timestamp_s(p) for p in all_pcds], dtype=np.float64)

    from scipy.optimize import minimize  # type: ignore

    t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
    t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))

    calibrated: list[CameraMaskInput] = []
    for cam in cameras:
        raw_dir = _find_sibling_raw_image_dir(cam.mask_dir)
        t_cam_tf = rig.camera_transforms.get(cam.name)
        if raw_dir is None or t_cam_tf is None:
            calibrated.append(cam)
            continue

        all_masks = list_mask_files(cam.mask_dir)
        valid_masks = [p for p in all_masks if t_start <= parse_timestamp_s(p) <= t_end]
        raw_imgs = list_mask_files(raw_dir)
        if not valid_masks or not raw_imgs:
            calibrated.append(cam)
            continue

        raw_ts = np.array([parse_timestamp_s(p) for p in raw_imgs], dtype=np.float64)
        sample_masks = (
            [valid_masks[int(i)] for i in np.linspace(0, len(valid_masks) - 1, max_scans, dtype=int)]
            if len(valid_masks) > max_scans
            else valid_masks
        )

        cfg = cam.config
        valid_fov = detect_chassis_occlusion_mask(all_masks, cfg.width, cfg.height, sample_count=60, edge_dilate_px=8)
        top_cut = int(0.10 * cfg.height)
        bot_cut = int(0.48 * cfg.height) if valid_fov is None else cfg.height

        frames_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for mp in sample_masks:
            t_m = parse_timestamp_s(mp)
            pi = int(np.argmin(np.abs(pcd_ts - t_m)))
            ri = int(np.argmin(np.abs(raw_ts - t_m)))
            if abs(float(pcd_ts[pi]) - t_m) > 0.25 or abs(float(raw_ts[ri]) - t_m) > 0.25:
                continue

            pts_xyzi = load_pcd_xyzi(all_pcds[pi])
            if len(pts_xyzi) < 50:
                continue
            pts_b = rig.T_base_lidar.apply(pts_xyzi[:, :3])
            ag, bg, cg, ok_pl = fit_local_ground_plane_with_status(pts_b)
            dz = (
                pts_b[:, 2] - (ag * pts_b[:, 0] + bg * pts_b[:, 1] + cg)
                if ok_pl
                else pts_b[:, 2]
            )
            p_wall = pts_b[(pts_b[:, 0] > 2.0) & (pts_b[:, 0] < 32.0) & (dz > 0.15) & (dz < 3.0)]
            if len(p_wall) < 20:
                continue
            az = np.arctan2(p_wall[:, 1], p_wall[:, 0])
            ps = p_wall[np.argsort(az)]
            rs = np.linalg.norm(ps, axis=1)
            jump = np.r_[False, np.abs(np.diff(rs)) > 1.2] | np.r_[np.abs(np.diff(rs)) > 1.2, False]
            edge_pts = ps[jump]
            if len(edge_pts) < 12:
                continue

            curb_pts = pts_b[(pts_b[:, 0] > 1.5) & (pts_b[:, 0] < 22.0) & (dz >= 0.12) & (dz <= 2.2)]
            g_pts = pts_b[(pts_b[:, 0] > 1.5) & (pts_b[:, 0] < 20.0) & (np.abs(dz) < 0.04)]
            if len(curb_pts) > 900:
                curb_pts = curb_pts[:: max(1, len(curb_pts) // 900)]
            if len(g_pts) > 900:
                g_pts = g_pts[:: max(1, len(g_pts) // 900)]

            im = cv2.imread(str(raw_imgs[ri]), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if im.shape[1] != cfg.width or im.shape[0] != cfg.height:
                im = cv2.resize(im, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)

            mask_bin = read_grayscale_mask(mp, cfg.width, cfg.height)
            if mask_bin is None:
                continue
            mask_road = mask_bin >= 127
            if valid_fov is not None:
                mask_road = mask_road & valid_fov

            edges = cv2.Canny(im, 50, 150)
            edges[:top_cut, :] = 0
            if valid_fov is not None:
                edges[~valid_fov] = 0
            else:
                edges[bot_cut:, :] = 0
            dist_tf = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
            t_cam = t_cam_tf.t[None, :]
            frames_data.append((edge_pts - t_cam, g_pts - t_cam, curb_pts - t_cam, mask_road, dist_tf))

        if len(frames_data) < 2:
            calibrated.append(cam)
            continue

        r0 = cfg.extrinsics.effective_r_base_opt()

        def _rotation_from_params(yaw_d: float, pitch_d: float, roll_d: float) -> np.ndarray:
            return rot_z(math.radians(yaw_d)) @ r0 @ rot_x(math.radians(-pitch_d)) @ rot_z(math.radians(roll_d))

        def _calib_cost(params: tuple[float, float, float]) -> float:
            yaw_d, pitch_d, roll_d = float(params[0]), float(params[1]), float(params[2])
            if abs(yaw_d) > 25.0 or abs(pitch_d) > 10.0 or abs(roll_d) > 10.0:
                return 200.0
            r_opt_base = _rotation_from_params(yaw_d, pitch_d, roll_d).T
            ed_list: list[float] = []
            curb_in, curb_tot, g_in, g_tot = 0, 0, 0, 0
            for edge_rel, g_rel, curb_rel, m_road, dtf in frames_data:
                po = (r_opt_base @ edge_rel.T).T
                ok = po[:, 2] > 1.0
                if int(ok.sum()) >= 6:
                    u = np.rint(cfg.fx * po[ok, 0] / po[ok, 2] + cfg.cx).astype(int)
                    v = np.rint(cfg.fy * po[ok, 1] / po[ok, 2] + cfg.cy).astype(int)
                    inb = (u >= 0) & (u < cfg.width) & (v >= top_cut) & (v < bot_cut)
                    if int(inb.sum()) >= 4:
                        ed_list.append(float(np.median(np.minimum(dtf[v[inb], u[inb]], 30.0))))
                for pts_rel, is_curb in ((curb_rel, True), (g_rel, False)):
                    if len(pts_rel) == 0:
                        continue
                    pc = (r_opt_base @ pts_rel.T).T
                    okp = pc[:, 2] > 0.5
                    if not np.any(okp):
                        continue
                    up = np.rint(cfg.fx * pc[okp, 0] / pc[okp, 2] + cfg.cx).astype(int)
                    vp = np.rint(cfg.fy * pc[okp, 1] / pc[okp, 2] + cfg.cy).astype(int)
                    inbp = (up >= 0) & (up < cfg.width) & (vp >= top_cut) & (vp < cfg.height)
                    if np.any(inbp):
                        hits = m_road[vp[inbp], up[inbp]]
                        if is_curb:
                            curb_in += int(hits.sum())
                            curb_tot += int(inbp.sum())
                        else:
                            g_in += int(hits.sum())
                            g_tot += int(inbp.sum())
            if not ed_list:
                return 200.0
            ed = float(np.mean(ed_list))
            curb_frac = float(curb_in) / float(max(curb_tot, 1))
            g_miss = 1.0 - float(g_in) / float(max(g_tot, 1))
            return ed + 100.0 * curb_frac + 15.0 * g_miss

        base_cost = _calib_cost((0.0, 0.0, 0.0))
        best_c = base_cost
        best_params = (0.0, 0.0, 0.0)
        for yd in np.linspace(-20.0, 20.0, 21):
            for pd in np.linspace(-5.0, 5.0, 5):
                for rd in np.linspace(-6.0, 6.0, 7):
                    c = _calib_cost((float(yd), float(pd), float(rd)))
                    if c < best_c:
                        best_c = c
                        best_params = (float(yd), float(pd), float(rd))

        opt_res = minimize(
            _calib_cost,
            best_params,
            method="Nelder-Mead",
            options={"maxiter": 90, "xatol": 0.05, "fatol": 0.01},
        )
        y_opt, p_opt, r_opt = float(opt_res.x[0]), float(opt_res.x[1]), float(opt_res.x[2])
        fin_cost = float(opt_res.fun)

        if fin_cost < min(0.92 * base_cost, 25.0) and (abs(y_opt) > 0.3 or abs(p_opt) > 0.3 or abs(r_opt) > 0.3):
            r_cal = _rotation_from_params(y_opt, p_opt, r_opt)
            new_ext = replace(
                cfg.extrinsics,
                r_base_opt=r_cal,
                pitch_deg=0.0,
                yaw_deg=0.0,
                roll_deg=0.0,
            )
            cam = replace(cam, config=replace(cfg, extrinsics=new_ext))
            print(
                f"[Calibration:{cam.name}] Refined extrinsics from LiDAR edges: "
                f"yaw={y_opt:+.2f} deg, pitch={p_opt:+.2f} deg, roll={r_opt:+.2f} deg "
                f"(cost {base_cost:.2f} -> {fin_cost:.2f})"
            )
        calibrated.append(cam)

    return calibrated


def _build_lidar_ground_plane_lookup(
    timestamps: Sequence[float],
    rig: SensorRig,
    lidar_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Pre-fit smoothed local LiDAR ground planes (a, b, c) in base_link for timestamps."""
    if not rig.has_lidar or not lidar_dir.is_dir() or not timestamps:
        return None
    all_pcds = sorted(lidar_dir.glob("*.pcd"))
    if not all_pcds:
        return None
    pcd_ts = np.array([parse_timestamp_s(p) for p in all_pcds], dtype=np.float64)

    # Bucket timestamps at 0.05s resolution so synchronized left/right frames reuse one .pcd load
    uniq_buckets = sorted({round(float(t) * 20.0) / 20.0 for t in timestamps})
    planes = np.zeros((len(uniq_buckets), 3), dtype=np.float64)
    ok_flags = np.zeros(len(uniq_buckets), dtype=bool)
    last_pi = -1
    last_plane = (0.0, 0.0, 0.0, False)

    for idx, t in enumerate(uniq_buckets):
        pi = int(np.argmin(np.abs(pcd_ts - t)))
        if abs(float(pcd_ts[pi]) - t) > 0.5:
            continue
        if pi == last_pi:
            a, b, c, ok = last_plane
        else:
            pts_xyzi = load_pcd_xyzi(all_pcds[pi])
            if len(pts_xyzi) < 50:
                continue
            pts_b = rig.T_base_lidar.apply(pts_xyzi[:, :3])
            a, b, c, ok = fit_local_ground_plane_with_status(pts_b)
            last_pi = pi
            last_plane = (a, b, c, ok)
        if ok:
            planes[idx] = (a, b, c)
            ok_flags[idx] = True

    if int(ok_flags.sum()) < 2:
        return None

    t_arr = np.asarray(uniq_buckets, dtype=np.float64)
    valid_i = np.flatnonzero(ok_flags)
    if not np.all(ok_flags):
        bad_i = np.flatnonzero(~ok_flags)
        for col in range(3):
            planes[bad_i, col] = np.interp(t_arr[bad_i], t_arr[valid_i], planes[valid_i, col])

    from scipy.ndimage import median_filter  # type: ignore

    for col in range(3):
        planes[:, col] = median_filter(planes[:, col], size=5, mode="nearest")

    return t_arr, planes[:, 0], planes[:, 1], planes[:, 2]


def build_ipm_road_map(
    cameras: Sequence[CameraMaskInput],
    traj: FusedTrajectory,
    output_dir: Path,
    *,
    output_name: str = "ipm_road_map_green.png",
    meta_name: str = "ipm_road_map_metadata.json",
    resolution: float = 0.05,
    fwd_min: float = 1.6,
    fwd_max: float = 13.5,
    lat: float = 12.5,
    prob_threshold: float = 0.50,
    min_mask_frac: float = 0.12,
    close_m: float = 0.25,
    bridge_unseen_m: float = 1.6,
    edge_sigma_px: float = 0.0,
    max_gsd_m: float = 0.22,
    use_dyn_attitude: bool = True,
    max_frames: int | None = None,
    debug_dir: Path | None = None,
    lidar_dir: Path | None = None,
    rig: SensorRig | None = None,
    use_lidar_normal_plane: bool = True,
) -> tuple[Path, Path, dict]:
    """Ray-cast camera masks onto ENU (via local LiDAR normal planes if available) and save green-on-black map."""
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

    cam_masks_map: dict[str, list[Path]] = {}
    all_valid_ts: list[float] = []
    for cam in cameras:
        masks = list_mask_files(cam.mask_dir, max_frames=max_frames)
        cam_masks_map[cam.name] = masks
        for mp in masks:
            t = parse_timestamp_s(mp)
            if t_start <= t <= t_end:
                all_valid_ts.append(t)

    plane_lookup = (
        _build_lidar_ground_plane_lookup(all_valid_ts, rig, lidar_dir)
        if use_lidar_normal_plane and rig is not None and lidar_dir is not None
        else None
    )
    if plane_lookup is not None:
        print(f"[IPM] Using LiDAR normal ground planes across {len(plane_lookup[0])} timestamps (fwd_min={min(fwd_min, 1.2):.1f} m).")

    from .ipm import compute_motion_frame_weight

    total_used = 0
    total_frames = 0
    total_skipped_empty = 0
    per_camera_stats: dict[str, dict] = {}
    tracks_by_cam: dict[str, list[tuple[int, int]]] = {}

    for cam in cameras:
        cfg = cam.config
        masks = cam_masks_map[cam.name]
        chassis_valid = detect_chassis_occlusion_mask(masks, cfg.width, cfg.height)
        valid_f32 = chassis_valid.astype(np.float32) if chassis_valid is not None else None
        cam_b = cfg.extrinsics.t_base_cam
        # When vehicle chassis is masked out cleanly, allow close rays (down to 1.0m) without close holes
        eff_fwd_min = min(fwd_min, 0.75) if valid_f32 is not None else (min(fwd_min, 1.0) if plane_lookup is not None else fwd_min)

        # Check if height_above_ground was manually overridden significantly relative to median LiDAR fit
        c_shift = 0.0
        if plane_lookup is not None:
            med_a = float(np.median(plane_lookup[1]))
            med_b = float(np.median(plane_lookup[2]))
            med_c = float(np.median(plane_lookup[3]))
            med_h_scan = float(cam_b[2] - (med_a * cam_b[0] + med_b * cam_b[1] + med_c))
            if abs(med_h_scan - cfg.height_above_ground) > 0.08:
                c_shift = med_h_scan - cfg.height_above_ground

        cam_used = 0
        cam_skipped_empty = 0
        cam_track: list[tuple[int, int]] = []
        prev_pose: tuple[float, float, float, float, float] | None = None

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

            plane_abc = None
            if plane_lookup is not None:
                tp_arr, a_arr, b_arr, c_arr = plane_lookup
                a_v = float(np.interp(t, tp_arr, a_arr))
                b_v = float(np.interp(t, tp_arr, b_arr))
                c_v = float(np.interp(t, tp_arr, c_arr)) + c_shift
                plane_abc = (a_v, b_v, c_v)

            pose = traj.pose_at(t)
            frame_w = compute_motion_frame_weight(pose, prev_pose)
            prev_pose = pose
            cam_rc = acc.add_observation(
                mask_u8=mask,
                pose=pose,
                cfg=cfg,
                fwd_min=eff_fwd_min,
                fwd_max=fwd_max,
                lat_half=lat,
                use_dyn_attitude=use_dyn_attitude,
                max_gsd_m=max_gsd_m,
                valid_mask_f32=valid_f32,
                ground_plane_abc=plane_abc,
                cam_in_base=cam_b,
                frame_weight=frame_w,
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
            "chassis_occlusion_masked": valid_f32 is not None,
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
        edge_sigma_px=edge_sigma_px,
        padding_px=pad_out,
        resolution_m=resolution,
        bridge_unseen_m=bridge_unseen_m,
    )

    out_path = output_dir / output_name
    write_image(out_path, green_map)

    grid_spec = acc.grid_spec_for_crop(
        r0=r0,
        c0=c0,
        pad_out=pad_out,
        height_px=int(green_map.shape[0]),
        width_px=int(green_map.shape[1]),
    )

    meta = {
        "output_image": str(out_path),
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
        keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= -0.5)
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


def overlay_ipm_on_pcd(
    pcd_path: Path,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_dir: Path,
    *,
    output_pcd_path: Path | None = None,
    resolution: float = 0.05,
    road_alpha_threshold: float = 0.5,
    ground_label: int = 1,
    cloth_resolution: float = 0.5,
    cloth_threshold: float = 0.14,
    cloth_iterations: int = 180,
    cloth_rigidness: int = 2,
    ransac_tile_size: float = 6.0,
    ransac_distance: float = 0.09,
    ransac_iterations: int = 200,
    min_normal_z: float = 0.85,
) -> tuple[Path, Path, Path, Path, dict]:
    """Overlay green IPM map on a single .pcd, intersect with RANSAC+CSF ground, and save green/blue .pcd + PNGs."""
    if not pcd_path.is_file():
        raise FileNotFoundError(f"Point cloud file not found: {pcd_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_pcd_path is None:
        output_pcd_path = output_dir / "lidar_ipm_overlay.pcd"

    xyz, intensity, _, _ = load_labeled_pointcloud(pcd_path)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    intensity = intensity[finite]
    if len(xyz) == 0:
        raise RuntimeError(f"Point cloud contains no valid finite points: {pcd_path}")

    ipm_bgr, ipm_grid = load_ipm_raster_and_grid(ipm_map_path, ipm_meta_path)
    drivable_mask = extract_drivable_mask_from_ipm(ipm_bgr, road_alpha_threshold=road_alpha_threshold)
    ipm_h, ipm_w = drivable_mask.shape

    # Step 1: Detect ground points in the point cloud using Inverted Cloth Simulation + Tiled RANSAC
    is_ground, z_ground_ref, ground_stats = segment_ground_ransac_csf(
        xyz,
        cloth_resolution=cloth_resolution,
        cloth_threshold=cloth_threshold,
        cloth_rigidness=cloth_rigidness,
        cloth_iterations=cloth_iterations,
        ransac_tile_size=ransac_tile_size,
        ransac_distance=ransac_distance,
        ransac_iterations=ransac_iterations,
        min_normal_z=min_normal_z,
    )

    # Step 2: Intersect LiDAR ground points with the overlaid IPM green road map
    cols = np.rint((xyz[:, 0] - ipm_grid.east_min_m) / ipm_grid.resolution_m_per_px).astype(np.int64)
    rows = np.rint((ipm_grid.north_max_m - xyz[:, 1]) / ipm_grid.resolution_m_per_px).astype(np.int64)
    in_map = (rows >= 0) & (rows < ipm_h) & (cols >= 0) & (cols < ipm_w)

    in_ipm_road = np.zeros(len(xyz), dtype=bool)
    if np.any(in_map):
        in_ipm_road[in_map] = drivable_mask[rows[in_map], cols[in_map]]

    is_road_ground = is_ground & in_ipm_road
    labels = np.where(is_road_ground, int(ground_label), 0).astype(np.uint32)
    rgb = colorize_ground_green_rest_blue(xyz, is_road_ground)

    with PointCloudStreamWriter(output_pcd_path) as writer:
        writer.write_chunk(xyz, intensity, labels, rgb)

    # Step 3: Build top-down LiDAR map and aligned green IPM overlay PNG
    pad = 2.0
    e_min = float(xyz[:, 0].min()) - pad
    e_max = float(xyz[:, 0].max()) + pad
    n_min = float(xyz[:, 1].min()) - pad
    n_max = float(xyz[:, 1].max()) + pad
    eff_res = max(float(resolution), 0.01)
    est_pixels = math.ceil((e_max - e_min) / eff_res) * math.ceil((n_max - n_min) / eff_res)
    if est_pixels > 16_000_000:
        eff_res = math.sqrt(((e_max - e_min) * (n_max - n_min)) / 16_000_000.0)

    z_rel = (xyz[:, 2].astype(np.float64) - z_ground_ref).astype(np.float32)
    acc = LidarGridAccumulator(e_min, e_max, n_min, n_max, eff_res)
    acc.add_scan(xyz[:, 0], xyz[:, 1], z_rel, intensity)
    lidar_bgr, lidar_grid = acc.render_cropped()

    lidar_map_path = output_dir / "lidar_topdown_map.png"
    write_image(lidar_map_path, lidar_bgr)

    aligned_ipm = remap_raster_to_grid(ipm_bgr, ipm_grid, lidar_grid)
    overlay_bgr = create_aligned_overlay(lidar_bgr, aligned_ipm)
    overlay_path = output_dir / "lidar_ipm_overlay.png"
    write_image(overlay_path, overlay_bgr)

    n_total = int(len(xyz))
    n_road_ground = int(is_road_ground.sum())
    meta = {
        "input_pcd": str(pcd_path),
        "output_pcd": str(output_pcd_path),
        "lidar_topdown_map": str(lidar_map_path),
        "lidar_ipm_overlay": str(overlay_path),
        "ipm_map": str(ipm_map_path),
        "ipm_meta": str(ipm_meta_path),
        "width_px": lidar_grid.width_px,
        "height_px": lidar_grid.height_px,
        "resolution_m_per_px": lidar_grid.resolution_m_per_px,
        "east_min_m": lidar_grid.east_min_m,
        "north_max_m": lidar_grid.north_max_m,
        "total_points": n_total,
        "ipm_overlap_points": int(in_ipm_road.sum()),
        "intersected_road_ground_points": n_road_ground,
        "non_ground_blue_points": n_total - n_road_ground,
        "ground_label": int(ground_label),
        **ground_stats,
    }
    meta_path = output_dir / "lidar_topdown_metadata.json"
    write_json(meta_path, meta)

    print(
        f"[OverlayPCD] {n_total:,} pts | CSF={ground_stats['csf_ground_points']:,}, "
        f"RANSAC={ground_stats['ransac_ground_points']:,}, "
        f"ground&IPM={n_road_ground:,} (green), rest={n_total - n_road_ground:,} (blue)"
    )
    print(f"[OverlayPCD] Saved 3D cloud: {output_pcd_path}")
    print(f"[OverlayPCD] Saved 2D maps:  {lidar_map_path.name} & {overlay_path.name} ({lidar_grid.width_px}x{lidar_grid.height_px})")
    return output_pcd_path, lidar_map_path, overlay_path, meta_path, meta


def segment_and_stitch_pointclouds(
    lidar_dir: Path,
    rig: SensorRig,
    traj: FusedTrajectory,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_path: Path,
    *,
    ground_only_path: Path | None = None,
    raw_ground_path: Path | None = None,
    per_scan_dir: Path | None = None,
    min_range: float = 1.5,
    max_range: float = 35.0,
    z_min: float | None = -0.5,
    z_max: float | None = None,
    ground_z_min: float = -0.5,
    ground_z_max: float = 0.12,
    road_alpha_threshold: float = 0.5,
    ground_label: int = 1,
    stride: int = 1,
    max_scans: int | None = None,
    use_dyn_attitude: bool = True,
    voxel_size: float = 0.0,
    enable_sor: bool = True,
    sor_mean_k: int = 50,
    sor_std_mul: float = 1.0,
) -> dict:
    """Segment LiDAR ground plane overlapping IPM map, run SOR on ground points, and stitch with full-height scans."""
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")

    ext = output_path.suffix.lower() or ".pcd"
    if ground_only_path is None:
        ground_only_path = output_path.with_name(f"ground_plane_cleaned{ext}")
    if raw_ground_path is None:
        raw_ground_path = output_path.with_name(f"ground_plane_raw{ext}")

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

    ng_buf_xyz: list[np.ndarray] = []
    ng_buf_int: list[np.ndarray] = []
    ng_buf_lbl: list[np.ndarray] = []
    ng_buf_count = 0
    ng_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    gp_buf_xyz: list[np.ndarray] = []
    gp_buf_int: list[np.ndarray] = []
    gp_buf_lbl: list[np.ndarray] = []
    gp_buf_count = 0
    gp_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    flush_threshold = 2_000_000

    def _flush_buffer(
        b_xyz: list[np.ndarray],
        b_int: list[np.ndarray],
        b_lbl: list[np.ndarray],
        out_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> int:
        if not b_xyz:
            return 0
        vx, vi, vl, _ = voxel_downsample_labeled(
            np.concatenate(b_xyz, axis=0),
            np.concatenate(b_int, axis=0),
            np.concatenate(b_lbl, axis=0),
            voxel_size=voxel_size,
            ground_label=ground_label,
        )
        out_chunks.append((vx, vi, vl))
        b_xyz.clear()
        b_int.clear()
        b_lbl.clear()
        return 0

    stream_writer = PointCloudStreamWriter(output_path) if voxel_size <= 0.0 else None
    raw_ground_writer = PointCloudStreamWriter(raw_ground_path) if voxel_size <= 0.0 else None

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
            keep = (r2 >= min_r2) & (r2 <= max_r2)
            if z_min is not None:
                keep &= z_rel >= z_min
            if z_max is not None:
                keep &= z_rel <= z_max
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
            not_ground = ~is_ground_plane
            labels = np.where(is_ground_plane, ground_label, 0).astype(np.uint32)

            if per_scan_dir is not None or stream_writer is not None:
                rgb = colorize_ground_points(is_ground_plane)

            if per_scan_dir is not None:
                scan_out = per_scan_dir / f"{pcd_path.stem}{output_path.suffix.lower()}"
                with PointCloudStreamWriter(scan_out) as sw:
                    sw.write_chunk(xyz_world, inten_keep, labels, rgb)

            if stream_writer is not None and raw_ground_writer is not None:
                if np.any(not_ground):
                    stream_writer.write_chunk(
                        xyz_world[not_ground], inten_keep[not_ground], labels[not_ground], rgb[not_ground]
                    )
                if np.any(is_ground_plane):
                    raw_ground_writer.write_chunk(
                        xyz_world[is_ground_plane],
                        inten_keep[is_ground_plane],
                        labels[is_ground_plane],
                        rgb[is_ground_plane],
                    )
            else:
                if np.any(not_ground):
                    ng_buf_xyz.append(xyz_world[not_ground])
                    ng_buf_int.append(inten_keep[not_ground])
                    ng_buf_lbl.append(labels[not_ground])
                    ng_buf_count += int(not_ground.sum())
                    if ng_buf_count >= flush_threshold:
                        ng_buf_count = _flush_buffer(ng_buf_xyz, ng_buf_int, ng_buf_lbl, ng_chunks)
                if np.any(is_ground_plane):
                    gp_buf_xyz.append(xyz_world[is_ground_plane])
                    gp_buf_int.append(inten_keep[is_ground_plane])
                    gp_buf_lbl.append(labels[is_ground_plane])
                    gp_buf_count += int(is_ground_plane.sum())
                    if gp_buf_count >= flush_threshold:
                        gp_buf_count = _flush_buffer(gp_buf_xyz, gp_buf_int, gp_buf_lbl, gp_chunks)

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
            _flush_buffer(ng_buf_xyz, ng_buf_int, ng_buf_lbl, ng_chunks)
            _flush_buffer(gp_buf_xyz, gp_buf_int, gp_buf_lbl, gp_chunks)

            if ng_chunks:
                ng_xyz, ng_int, ng_lbl, ng_rgb = voxel_downsample_labeled(
                    np.concatenate([c[0] for c in ng_chunks], axis=0),
                    np.concatenate([c[1] for c in ng_chunks], axis=0),
                    np.concatenate([c[2] for c in ng_chunks], axis=0),
                    voxel_size=voxel_size,
                    ground_label=ground_label,
                )
            else:
                ng_xyz = np.empty((0, 3), dtype=np.float32)
                ng_int = np.empty((0,), dtype=np.float32)
                ng_lbl = np.empty((0,), dtype=np.uint32)
                ng_rgb = np.empty((0, 3), dtype=np.uint8)

            if gp_chunks:
                g_xyz, g_int, g_lbl, g_rgb = voxel_downsample_labeled(
                    np.concatenate([c[0] for c in gp_chunks], axis=0),
                    np.concatenate([c[1] for c in gp_chunks], axis=0),
                    np.concatenate([c[2] for c in gp_chunks], axis=0),
                    voxel_size=voxel_size,
                    ground_label=ground_label,
                )
            else:
                g_xyz = np.empty((0, 3), dtype=np.float32)
                g_int = np.empty((0,), dtype=np.float32)
                g_lbl = np.empty((0,), dtype=np.uint32)
                g_rgb = np.empty((0, 3), dtype=np.uint8)

            with PointCloudStreamWriter(raw_ground_path) as rgw:
                rgw.write_chunk(g_xyz, g_int, g_lbl, g_rgb)
                raw_ground_saved = rgw.count
        else:
            assert raw_ground_writer is not None
            raw_ground_saved = raw_ground_writer.close()
            if raw_ground_saved > 0:
                g_xyz, g_int, g_lbl, g_rgb = load_labeled_pointcloud(raw_ground_path)
            else:
                g_xyz = np.empty((0, 3), dtype=np.float32)
                g_int = np.empty((0,), dtype=np.float32)
                g_lbl = np.empty((0,), dtype=np.uint32)
                g_rgb = np.empty((0, 3), dtype=np.uint8)

        if enable_sor and len(g_xyz) > 0:
            inliers = statistical_outlier_removal(g_xyz, mean_k=sor_mean_k, std_dev_mul=sor_std_mul)
            g_xyz_clean = g_xyz[inliers]
            g_int_clean = g_int[inliers]
            g_lbl_clean = g_lbl[inliers]
            g_rgb_clean = g_rgb[inliers]
            print(
                f"[SOR] Ground plane filtered: {len(g_xyz):,} -> {len(g_xyz_clean):,} pts "
                f"(removed {len(g_xyz) - len(g_xyz_clean):,} outliers, mean_k={sor_mean_k}, std_mul={sor_std_mul})"
            )
        else:
            g_xyz_clean, g_int_clean, g_lbl_clean, g_rgb_clean = g_xyz, g_int, g_lbl, g_rgb

        with PointCloudStreamWriter(ground_only_path) as gw:
            gw.write_chunk(g_xyz_clean, g_int_clean, g_lbl_clean, g_rgb_clean)
            final_ground = gw.count

        if voxel_size > 0.0:
            with PointCloudStreamWriter(output_path) as sw:
                sw.write_chunk(ng_xyz, ng_int, ng_lbl, ng_rgb)
                sw.write_chunk(g_xyz_clean, g_int_clean, g_lbl_clean, g_rgb_clean)
                final_total = sw.count
        else:
            assert stream_writer is not None
            if len(g_xyz_clean) > 0:
                stream_writer.write_chunk(g_xyz_clean, g_int_clean, g_lbl_clean, g_rgb_clean)
            final_total = stream_writer.close()
    finally:
        if stream_writer is not None:
            stream_writer.close()
        if raw_ground_writer is not None:
            raw_ground_writer.close()

    meta = {
        "output_point_cloud": str(output_path),
        "ground_raw_point_cloud": str(raw_ground_path),
        "ground_only_point_cloud": str(ground_only_path),
        "per_scan_dir": str(per_scan_dir) if per_scan_dir else None,
        "ipm_map": str(ipm_map_path),
        "ipm_meta": str(ipm_meta_path),
        "scans_used": scans_used,
        "scans_total": len(pcds),
        "total_points": int(final_total),
        "ground_plane_raw_points": int(raw_ground_saved),
        "ground_plane_points": int(final_ground),
        "non_ground_points": int(final_total - final_ground),
        "sor_enabled": bool(enable_sor),
        "sor_removed_points": int(raw_ground_saved - final_ground),
        "sor_mean_k": int(sor_mean_k),
        "sor_std_mul": float(sor_std_mul),
        "ground_label": int(ground_label),
        "non_ground_label": 0,
        "z_min_m": z_min,
        "z_max_m": z_max,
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
        f"({final_total:,} total pts, {final_ground:,} cleaned ground-plane pts, "
        f"{final_total - final_ground:,} other pts)"
    )
    print(f"[Segment] Saved raw ground-plane cloud: {raw_ground_path} ({raw_ground_saved:,} pts)")
    print(f"[Segment] Saved cleaned ground-plane cloud: {ground_only_path} ({final_ground:,} pts)")
    print(f"[Segment] Metadata: {meta_out}")
    return meta
