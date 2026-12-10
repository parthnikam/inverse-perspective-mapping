"""Unified end-to-end pipeline: GPS+IMU fusion, IPM green road map, LiDAR top-down map, and aligned overlay."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from build_campus_ipm_map import add_ipm_args
from ipm_pipeline import FusedTrajectory, build_ipm_road_map, build_lidar_and_overlay, resolve_camera_config
from lidar_topdown_overlay import add_lidar_args


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "data_root",
        nargs="?",
        type=Path,
        default=Path("/home/ceamthoragx/Downloads/NewCampusMap/campus_mavro_extract"),
        help="Dataset root folder containing camera_mask/, camera_info/, gps/, imu/, lidar/, tf/.",
    )
    ap.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to data_root).")
    ap.add_argument("--output-name", default="ipm_road_map_green.png", help="Filename for the green IPM road map.")
    ap.add_argument("--debug-dir", type=Path, default=None, help="Optional directory for IPM probability/track debug PNGs.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    ap.add_argument("--skip-lidar", action="store_true", help="Only build the green IPM road map.")
    add_ipm_args(ap)
    add_lidar_args(ap)
    args = ap.parse_args()

    out_dir = args.output_dir or args.data_root
    cfg = resolve_camera_config(
        args.data_root,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        cam_height=args.cam_height,
        cam_pitch=args.cam_pitch,
        cam_yaw=args.cam_yaw,
    )
    traj = FusedTrajectory(args.data_root / "gps" / "gps.csv", args.data_root / "imu" / "imu.csv")
    print(
        f"[Fusion] {len(traj.t_gps)} GPS, {len(traj.t_imu)} IMU | "
        f"gyro bias={math.degrees(traj.gyro_bias_rad_s):.4f} deg/s | "
        f"course RMSE={traj.heading_rmse_deg:.2f} deg | "
        f"intrinsics=({cfg.fx:.1f}, {cfg.fy:.1f}, {cfg.cx:.1f}, {cfg.cy:.1f}) | "
        f"lever arm=({cfg.gps_to_cam_fwd:.2f}, {cfg.gps_to_cam_left:.2f}) m"
    )

    ipm_map_path, ipm_meta_path, _ = build_ipm_road_map(
        data_root=args.data_root,
        traj=traj,
        cfg=cfg,
        output_dir=out_dir,
        output_name=args.output_name,
        resolution=args.resolution,
        fwd_min=args.fwd_min,
        fwd_max=args.fwd_max,
        lat=args.lat,
        prob_threshold=args.prob_threshold,
        min_mask_frac=args.min_mask_frac,
        close_m=args.close_m,
        use_dyn_attitude=not args.no_dyn_attitude,
        max_frames=args.max_frames,
        debug_dir=args.debug_dir,
    )

    if not args.skip_lidar:
        build_lidar_and_overlay(
            data_root=args.data_root,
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
