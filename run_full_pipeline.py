"""Unified end-to-end pipeline: URDF sensors, GPS+IMU fusion, multi-camera IPM, and LiDAR overlay."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ipm_pipeline import (
    build_ipm_road_map,
    build_lidar_and_overlay,
    calibrate_camera_extrinsics_from_lidar,
    calibrate_camera_heights_from_lidar,
    load_fused_trajectory,
)
from ipm_pipeline.cli import (
    add_common_io_args,
    add_ipm_args,
    add_lidar_args,
    add_sensor_rig_args,
    collect_camera_mask_dirs,
    resolve_camera_inputs_from_args,
    resolve_rig_from_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_io_args(ap)
    add_sensor_rig_args(ap)
    add_ipm_args(ap)
    add_lidar_args(ap)
    ap.add_argument("--output-name", default="ipm_road_map_green.png", help="Filename for the green IPM road map.")
    ap.add_argument("--debug-dir", type=Path, default=None, help="Optional directory for IPM probability/track debug PNGs.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    ap.add_argument("--skip-lidar", action="store_true", help="Only build the green IPM road map.")
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    mask_dirs = collect_camera_mask_dirs(args)

    rig = resolve_rig_from_args(args, tuple(mask_dirs.keys()), require_lidar=not args.skip_lidar)
    cameras = resolve_camera_inputs_from_args(args, rig, mask_dirs)
    traj = load_fused_trajectory(data_dir, rig=rig)
    lidar_dir = args.lidar_dir.expanduser().resolve() if args.lidar_dir else (data_dir / "lidar")
    if args.cam_height is None and args.base_height is None and not args.no_lidar_height:
        cameras = calibrate_camera_heights_from_lidar(
            cameras, rig, traj, lidar_dir, use_dyn_attitude=not args.no_dyn_attitude
        )
    user_rot_override = (args.cam_pitch != 0.0) or (args.cam_yaw != 0.0) or (args.cam_roll != 0.0)
    if not args.no_extrinsic_calib and not user_rot_override:
        cameras = calibrate_camera_extrinsics_from_lidar(cameras, rig, traj, lidar_dir)

    print(
        f"[Fusion] {len(traj.t_gps)} GPS, {len(traj.t_imu)} IMU | "
        f"gyro bias={math.degrees(traj.gyro_bias_rad_s):.4f} deg/s | "
        f"course RMSE={traj.heading_rmse_deg:.2f} deg"
    )
    for cam in cameras:
        c = cam.config
        print(
            f"[Camera:{cam.name}] link={rig.camera_links.get(cam.name)} | "
            f"K=({c.fx:.1f}, {c.fy:.1f}, {c.cx:.1f}, {c.cy:.1f}) | "
            f"height={c.height_above_ground:.3f} m | "
            f"lever=({c.gps_to_cam_fwd:.2f}, {c.gps_to_cam_left:.2f}) m"
        )

    ipm_map_path, ipm_meta_path, _ = build_ipm_road_map(
        cameras=cameras,
        traj=traj,
        output_dir=out_dir,
        output_name=args.output_name,
        resolution=args.resolution,
        fwd_min=args.fwd_min,
        fwd_max=args.fwd_max,
        lat=args.lat,
        prob_threshold=args.prob_threshold,
        min_mask_frac=args.min_mask_frac,
        close_m=args.close_m,
        bridge_unseen_m=args.bridge_unseen_m,
        edge_sigma_px=args.edge_sigma,
        max_gsd_m=args.max_gsd,
        use_dyn_attitude=not args.no_dyn_attitude,
        max_frames=args.max_frames,
        debug_dir=args.debug_dir.expanduser().resolve() if args.debug_dir else None,
        lidar_dir=lidar_dir,
        rig=rig,
        use_lidar_normal_plane=not args.no_lidar_normal,
    )

    if not args.skip_lidar:
        build_lidar_and_overlay(
            lidar_dir=lidar_dir,
            rig=rig,
            traj=traj,
            ipm_map_path=ipm_map_path,
            ipm_meta_path=ipm_meta_path,
            output_dir=out_dir,
            resolution=args.lidar_resolution,
            min_range=args.min_range,
            max_range=args.max_range,
            stride=args.stride,
            max_scans=args.max_scans,
            use_dyn_attitude=not args.no_dyn_attitude,
        )


if __name__ == "__main__":
    main()
