"""CLI to build a green-on-black top-down road map from camera masks, GPS, and IMU via IPM."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ipm_pipeline import FusedTrajectory, build_ipm_road_map, resolve_camera_config


def add_ipm_args(ap: argparse.ArgumentParser) -> None:
    """Attach IPM road-mapping CLI options to an ArgumentParser."""
    ap.add_argument("--resolution", type=float, default=0.05, help="Output map resolution in meters/pixel.")
    ap.add_argument("--fwd-min", type=float, default=1.8, help="Minimum forward IPM range (m).")
    ap.add_argument("--fwd-max", type=float, default=13.5, help="Maximum forward IPM range (m).")
    ap.add_argument("--lat", type=float, default=11.0, help="Lateral half-width of IPM projection (m).")
    ap.add_argument("--fx", type=float, default=None, help="Override camera fx (px).")
    ap.add_argument("--fy", type=float, default=None, help="Override camera fy (px).")
    ap.add_argument("--cx", type=float, default=None, help="Override camera cx (px).")
    ap.add_argument("--cy", type=float, default=None, help="Override camera cy (px).")
    ap.add_argument("--cam-height", type=float, default=0.72, help="Camera height above ground (m).")
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="Static camera pitch down (deg).")
    ap.add_argument("--cam-yaw", type=float, default=0.0, help="Static camera yaw left (deg).")
    ap.add_argument("--prob-threshold", type=float, default=0.40, help="Road probability threshold (0-1).")
    ap.add_argument("--min-mask-frac", type=float, default=0.12, help="Skip blank/failed masks below this road ratio.")
    ap.add_argument("--close-m", type=float, default=2.0, help="Morphological close kernel diameter (m).")
    ap.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed mask frames.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/ceamthoragx/Downloads/NewCampusMap/campus_mavro_extract"),
        help="Dataset root containing camera_mask/, camera_info/, gps/, imu/, tf/.",
    )
    ap.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to --data-root).")
    ap.add_argument("--output-name", default="ipm_road_map_green.png", help="Output green map filename.")
    ap.add_argument("--debug-dir", type=Path, default=None, help="Optional directory for probability/track debug PNGs.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    add_ipm_args(ap)
    args = ap.parse_args()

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
        f"lever arm=({cfg.gps_to_cam_fwd:.2f}, {cfg.gps_to_cam_left:.2f}) m"
    )

    build_ipm_road_map(
        data_root=args.data_root,
        traj=traj,
        cfg=cfg,
        output_dir=args.output_dir,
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


if __name__ == "__main__":
    main()
