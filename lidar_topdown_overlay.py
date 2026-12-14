#!/usr/bin/env python3
"""Overlay an IPM green road map onto a single .pcd file, segment ground via RANSAC + Inverted Cloth, and color green/blue."""

from __future__ import annotations

import argparse
from pathlib import Path

from ipm_pipeline import overlay_ipm_on_pcd
from ipm_pipeline.cli import add_csf_ransac_args


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pcd", type=Path, required=True, help="Input single .pcd (or .ply) file in ENU coordinates.")
    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output folder where colored .pcd, top-down overlay PNGs, and metadata are saved.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output point cloud path (.pcd or .ply; defaults to <output-dir>/lidar_ipm_overlay.pcd).",
    )
    ap.add_argument(
        "--ipm-map",
        type=Path,
        default=None,
        help="Path to green IPM road map PNG (defaults to <output-dir>/ipm_road_map_green.png).",
    )
    ap.add_argument(
        "--ipm-meta",
        type=Path,
        default=None,
        help="Path to IPM metadata JSON (defaults to <output-dir>/ipm_road_map_metadata.json).",
    )
    ap.add_argument("--lidar-resolution", type=float, default=0.05, help="Top-down LiDAR raster resolution (m/px).")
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
        help="Semantic label written to green road-ground points (0 = blue non-ground/non-road).",
    )
    add_csf_ransac_args(ap)
    args = ap.parse_args()

    if args.ground_label <= 0:
        ap.error("--ground-label must be a positive integer.")

    pcd_path = args.pcd.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    ipm_map = (args.ipm_map or (out_dir / "ipm_road_map_green.png")).expanduser().resolve()
    ipm_meta = (args.ipm_meta or (out_dir / "ipm_road_map_metadata.json")).expanduser().resolve()
    output_pcd = args.output.expanduser().resolve() if args.output is not None else None

    overlay_ipm_on_pcd(
        pcd_path=pcd_path,
        ipm_map_path=ipm_map,
        ipm_meta_path=ipm_meta,
        output_dir=out_dir,
        output_pcd_path=output_pcd,
        resolution=args.lidar_resolution,
        road_alpha_threshold=args.road_alpha_threshold,
        ground_label=args.ground_label,
        cloth_resolution=args.cloth_resolution,
        cloth_threshold=args.cloth_threshold,
        cloth_iterations=args.cloth_iterations,
        cloth_rigidness=args.cloth_rigidness,
        ransac_tile_size=args.ransac_tile_size,
        ransac_distance=args.ransac_distance,
        ransac_iterations=args.ransac_iterations,
        min_normal_z=args.min_normal_z,
    )


if __name__ == "__main__":
    main()
