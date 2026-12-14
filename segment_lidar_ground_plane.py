#!/usr/bin/env python3
"""Segment LiDAR point clouds using an aligned IPM drivable-area map and stitch into one file."""

from __future__ import annotations

import argparse
from pathlib import Path

from ipm_pipeline import load_fused_trajectory, segment_and_stitch_pointclouds
from ipm_pipeline.cli import (
    add_common_io_args,
    add_lidar_args,
    add_sensor_rig_args,
    resolve_rig_from_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Segment LiDAR point clouds where ground-plane points overlap the green IPM "
            "drivable-area overlay and stitch all scans into one point cloud file."
        )
    )
    add_common_io_args(ap)
    add_sensor_rig_args(ap)
    add_lidar_args(ap)
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output stitched point cloud path (.pcd or .ply; defaults to <output-dir>/segmented_stitched_lidar.pcd).",
    )
    ap.add_argument(
        "--ground-only-output",
        type=Path,
        default=None,
        help="Output path (.pcd or .ply) for SOR-cleaned ground-plane points (defaults to <output-dir>/ground_plane_cleaned.pcd).",
    )
    ap.add_argument(
        "--raw-ground-output",
        type=Path,
        default=None,
        help="Output path (.pcd or .ply) for raw ground-plane points before SOR (defaults to <output-dir>/ground_plane_raw.pcd).",
    )
    ap.add_argument(
        "--save-per-scan-dir",
        type=Path,
        default=None,
        help="Optional directory to also save each individually segmented scan.",
    )
    ap.add_argument("--ipm-map", type=Path, default=None, help="Path to green IPM road map PNG.")
    ap.add_argument("--ipm-meta", type=Path, default=None, help="Path to IPM metadata JSON.")
    ap.add_argument("--z-min", type=float, default=-0.5, help="Minimum height relative to local ground (m).")
    ap.add_argument("--z-max", type=float, default=None, help="Optional maximum height relative to local ground (m; default keeps full scan height).")
    ap.add_argument(
        "--ground-z-min",
        type=float,
        default=-0.5,
        help="Minimum height relative to local ground to count as ground plane (m).",
    )
    ap.add_argument(
        "--ground-z-max",
        "--max-ground-height",
        dest="ground_z_max",
        type=float,
        default=0.12,
        help="Maximum height relative to local ground to count as ground plane (m; filters sidewalks/buildings).",
    )
    ap.add_argument(
        "--sor-mean-k",
        type=int,
        default=50,
        help="Number of nearest neighbors for Statistical Outlier Removal on ground plane points.",
    )
    ap.add_argument(
        "--sor-std-mul",
        type=float,
        default=1.0,
        help="Standard deviation multiplier threshold for Statistical Outlier Removal.",
    )
    ap.add_argument("--no-sor", action="store_true", help="Disable Statistical Outlier Removal on ground plane points.")
    ap.add_argument(
        "--road-alpha-threshold",
        type=float,
        default=0.5,
        help="Green-channel alpha threshold (0..1) defining drivable area on the IPM map.",
    )
    ap.add_argument(
        "--ground-label",
        type=int,
        default=1,
        help="Integer semantic label assigned to drivable ground-plane points (default: 1).",
    )
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch compensation.")
    ap.add_argument(
        "--voxel-size",
        type=float,
        default=0.0,
        help="Optional voxel downsampling size in meters for the stitched point cloud (0 disables).",
    )

    args = ap.parse_args()

    if args.voxel_size < 0.0:
        ap.error("--voxel-size cannot be negative.")
    if args.stride < 1:
        ap.error("--stride must be >= 1.")
    if args.ground_label <= 0:
        ap.error("--ground-label must be a positive integer (0 is reserved for non-ground/non-drivable).")

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    output_path = (args.output or (out_dir / "segmented_stitched_lidar.pcd")).expanduser().resolve()

    ipm_map = (args.ipm_map or (out_dir / "ipm_road_map_green.png")).expanduser().resolve()
    ipm_meta = (args.ipm_meta or (out_dir / "ipm_road_map_metadata.json")).expanduser().resolve()

    rig = resolve_rig_from_args(args, camera_names=(), require_lidar=True)
    traj = load_fused_trajectory(data_dir, rig=rig)
    lidar_dir = (args.lidar_dir.expanduser().resolve() if args.lidar_dir else (data_dir / "lidar"))

    segment_and_stitch_pointclouds(
        lidar_dir=lidar_dir,
        rig=rig,
        traj=traj,
        ipm_map_path=ipm_map,
        ipm_meta_path=ipm_meta,
        output_path=output_path,
        ground_only_path=args.ground_only_output.expanduser().resolve() if args.ground_only_output else None,
        raw_ground_path=args.raw_ground_output.expanduser().resolve() if args.raw_ground_output else None,
        per_scan_dir=args.save_per_scan_dir.expanduser().resolve() if args.save_per_scan_dir else None,
        min_range=args.min_range,
        max_range=args.max_range,
        z_min=args.z_min,
        z_max=args.z_max,
        ground_z_min=args.ground_z_min,
        ground_z_max=args.ground_z_max,
        road_alpha_threshold=args.road_alpha_threshold,
        ground_label=args.ground_label,
        stride=args.stride,
        max_scans=args.max_scans,
        use_dyn_attitude=not args.no_dyn_attitude,
        voxel_size=args.voxel_size,
        enable_sor=not args.no_sor,
        sor_mean_k=args.sor_mean_k,
        sor_std_mul=args.sor_std_mul,
    )


if __name__ == "__main__":
    main()
