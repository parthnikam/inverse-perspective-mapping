"""CLI to build a green-on-black top-down road map from multi-camera masks, GPS, IMU, and URDF."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ipm_pipeline import build_ipm_road_map, calibrate_camera_heights_from_lidar, load_fused_trajectory
from ipm_pipeline.cli import (
    add_common_io_args,
    add_ipm_args,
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
    ap.add_argument("--output-name", default="ipm_road_map_green.png", help="Output green map filename.")
    ap.add_argument("--debug-dir", type=Path, default=None, help="Optional directory for probability/track debug PNGs.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    mask_dirs = collect_camera_mask_dirs(args)

    rig = resolve_rig_from_args(args, tuple(mask_dirs.keys()), require_lidar=False)
    cameras = resolve_camera_inputs_from_args(args, rig, mask_dirs)
    traj = load_fused_trajectory(data_dir, rig=rig)
    if args.cam_height is None and args.base_height is None and not args.no_lidar_height:
        cameras = calibrate_camera_heights_from_lidar(
            cameras, rig, traj, data_dir / "lidar", use_dyn_attitude=not args.no_dyn_attitude
        )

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

    build_ipm_road_map(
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
        edge_sigma_px=args.edge_sigma,
        max_gsd_m=args.max_gsd,
        use_dyn_attitude=not args.no_dyn_attitude,
        max_frames=args.max_frames,
        debug_dir=args.debug_dir.expanduser().resolve() if args.debug_dir else None,
    )


if __name__ == "__main__":
    main()
