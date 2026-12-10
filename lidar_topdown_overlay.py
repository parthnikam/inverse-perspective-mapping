"""CLI to render a top-down LiDAR map and overlay an aligned green IPM road map."""

from __future__ import annotations

import argparse
from pathlib import Path

from ipm_pipeline import FusedTrajectory, build_lidar_and_overlay


def add_lidar_args(ap: argparse.ArgumentParser) -> None:
    """Attach LiDAR top-down mapping CLI options to an ArgumentParser."""
    ap.add_argument("--lidar-resolution", type=float, default=0.05, help="LiDAR raster resolution (m/px).")
    ap.add_argument("--min-range", type=float, default=1.5, help="Ignore LiDAR returns closer than this (m).")
    ap.add_argument("--max-range", type=float, default=35.0, help="Ignore LiDAR returns farther than this (m).")
    ap.add_argument("--stride", type=int, default=1, help="Process every N-th LiDAR scan.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional cap on processed LiDAR scans.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/ceamthoragx/Downloads/NewCampusMap/campus_mavro_extract"),
        help="Dataset root containing lidar/, gps/, imu/, tf/.",
    )
    ap.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to --data-root).")
    ap.add_argument("--ipm-map", type=Path, default=None, help="Path to green IPM road map PNG.")
    ap.add_argument("--ipm-meta", type=Path, default=None, help="Path to IPM metadata JSON.")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    add_lidar_args(ap)
    args = ap.parse_args()

    out_dir = args.output_dir or args.data_root
    ipm_map = args.ipm_map or (out_dir / "ipm_road_map_green.png")
    ipm_meta = args.ipm_meta or (out_dir / "ipm_road_map_metadata.json")
    if not ipm_map.is_file():
        ipm_map = args.data_root / "ipm_road_map_green.png"
        ipm_meta = args.data_root / "ipm_road_map_metadata.json"

    traj = FusedTrajectory(args.data_root / "gps" / "gps.csv", args.data_root / "imu" / "imu.csv")
    build_lidar_and_overlay(
        data_root=args.data_root,
        traj=traj,
        ipm_map_path=ipm_map,
        ipm_meta_path=ipm_meta,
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
