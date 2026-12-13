"""CLI to render a top-down LiDAR map and overlay an aligned green IPM road map."""

from __future__ import annotations

import argparse
from pathlib import Path

from ipm_pipeline import build_lidar_and_overlay, load_fused_trajectory
from ipm_pipeline.cli import (
    add_common_io_args,
    add_lidar_args,
    add_sensor_rig_args,
    resolve_rig_from_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_io_args(ap)
    add_sensor_rig_args(ap)
    add_lidar_args(ap)
    ap.add_argument("--ipm-map", type=Path, default=None, help="Path to green IPM road map PNG (defaults to <output-dir>/ipm_road_map_green.png).")
    ap.add_argument("--ipm-meta", type=Path, default=None, help="Path to IPM metadata JSON (defaults to <output-dir>/ipm_road_map_metadata.json).")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    ipm_map = (args.ipm_map or (out_dir / "ipm_road_map_green.png")).expanduser().resolve()
    ipm_meta = (args.ipm_meta or (out_dir / "ipm_road_map_metadata.json")).expanduser().resolve()

    rig = resolve_rig_from_args(args, camera_names=(), require_lidar=True)
    traj = load_fused_trajectory(data_dir, rig=rig)
    lidar_dir = (args.lidar_dir.expanduser().resolve() if args.lidar_dir else (data_dir / "lidar"))

    build_lidar_and_overlay(
        lidar_dir=lidar_dir,
        rig=rig,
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
