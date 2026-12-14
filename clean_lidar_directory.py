#!/usr/bin/env python3
"""Clean a directory of LiDAR point clouds (de-bunching, outlier removal, and layer collapsing) into one file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ipm_pipeline import (
    PointCloudStreamWriter,
    collapse_multiple_layers,
    fit_local_ground_plane,
    level_points_to_enu,
    load_fused_trajectory,
    load_labeled_pointcloud,
    load_pcd_xyzi,
    load_sensor_rig,
    parse_timestamp_s,
    statistical_outlier_removal,
    transform_scan_to_level,
    voxel_downsample_cloud,
)


def _load_scan_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (xyz, intensity, labels, rgb) and drop non-finite points."""
    xyz, inten, lbl, rgb = load_labeled_pointcloud(path)
    if len(xyz) == 0:
        return xyz, inten, lbl, rgb
    finite = np.isfinite(xyz).all(axis=1)
    if not np.all(finite):
        xyz, inten, lbl, rgb = xyz[finite], inten[finite], lbl[finite], rgb[finite]
    return xyz, inten, lbl, rgb


def clean_and_merge_lidar_dir(
    lidar_dir: Path,
    output_path: Path,
    *,
    data_dir: Path | None = None,
    urdf_path: Path | None = None,
    tf_dir: Path | None = None,
    stride: int = 1,
    max_scans: int | None = None,
    min_range: float = 1.5,
    max_range: float = 35.0,
    z_min: float | None = None,
    z_max: float | None = None,
    use_dyn_attitude: bool = True,
    voxel_size: float = 0.08,
    enable_sor: bool = True,
    sor_mean_k: int = 50,
    sor_std_mul: float = 1.0,
    collapse_layers: bool = True,
    layer_cell_size: float = 0.15,
    layer_gap: float = 0.25,
    max_layer_thickness: float = 0.40,
) -> dict:
    """Load a directory of .pcd/.ply files, optionally align via GPS+IMU, clean, and save to one file."""
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"LiDAR directory not found: {lidar_dir}")

    files = sorted(p for p in lidar_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pcd", ".ply"))[::stride]
    if max_scans is not None:
        files = files[:max_scans]
    if not files:
        raise FileNotFoundError(f"No .pcd or .ply files found in {lidar_dir}")

    align_poses = data_dir is not None
    if align_poses:
        if urdf_path is None and tf_dir is None:
            raise ValueError("Provide --urdf or --tf-dir when using --data-dir to align raw scans.")
        rig = load_sensor_rig(urdf_path=urdf_path, tf_dir=tf_dir, camera_names=(), require_lidar=True)
        traj = load_fused_trajectory(data_dir, rig=rig)
        t_start = max(float(traj.t_gps[0]), float(traj.t_imu[0]))
        t_end = min(float(traj.t_gps[-1]), float(traj.t_imu[-1]))
        min_r2 = min_range ** 2
        max_r2 = max_range ** 2
    else:
        rig = None
        traj = None
        t_start = -float("inf")
        t_end = float("inf")
        min_r2 = 0.0
        max_r2 = float("inf")

    buf_xyz: list[np.ndarray] = []
    buf_int: list[np.ndarray] = []
    buf_lbl: list[np.ndarray] = []
    buf_rgb: list[np.ndarray] = []
    buf_count = 0
    flush_threshold = 2_000_000
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _flush() -> None:
        nonlocal buf_count
        if not buf_xyz:
            return
        c_xyz = np.concatenate(buf_xyz, axis=0)
        c_int = np.concatenate(buf_int, axis=0)
        c_lbl = np.concatenate(buf_lbl, axis=0)
        c_rgb = np.concatenate(buf_rgb, axis=0)
        if voxel_size > 0.0:
            c_xyz, c_int, c_lbl, c_rgb = voxel_downsample_cloud(c_xyz, c_int, c_lbl, c_rgb, voxel_size)
        chunks.append((c_xyz, c_int, c_lbl, c_rgb))
        buf_xyz.clear()
        buf_int.clear()
        buf_lbl.clear()
        buf_rgb.clear()
        buf_count = 0

    files_used = 0
    raw_points = 0
    for idx, fpath in enumerate(files):
        if align_poses:
            assert rig is not None and traj is not None
            ts = parse_timestamp_s(fpath)
            if ts < t_start or ts > t_end:
                continue
            pts_xyzi = load_pcd_xyzi(fpath)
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
            we, wn = level_points_to_enu(pts_level[keep], e, n, yaw)
            xyz = np.column_stack((we, wn, z_rel[keep])).astype(np.float32)
            inten = pts_xyzi[keep, 3].astype(np.float32)
            lbl = np.zeros(len(xyz), dtype=np.uint32)
            rgb = np.full((len(xyz), 3), 255, dtype=np.uint8)
        else:
            xyz, inten, lbl, rgb = _load_scan_arrays(fpath)
            if len(xyz) == 0:
                continue
            if z_min is not None or z_max is not None:
                keep = np.ones(len(xyz), dtype=bool)
                if z_min is not None:
                    keep &= xyz[:, 2] >= z_min
                if z_max is not None:
                    keep &= xyz[:, 2] <= z_max
                if not np.any(keep):
                    continue
                xyz, inten, lbl, rgb = xyz[keep], inten[keep], lbl[keep], rgb[keep]

        buf_xyz.append(xyz)
        buf_int.append(inten)
        buf_lbl.append(lbl)
        buf_rgb.append(rgb)
        buf_count += len(xyz)
        raw_points += len(xyz)
        files_used += 1

        if buf_count >= flush_threshold:
            _flush()
        if (idx + 1) % 200 == 0 or (idx + 1) == len(files):
            print(f"[Clean] Loaded {idx + 1}/{len(files)} files ({raw_points:,} raw pts)...", flush=True)

    _flush()
    if files_used == 0 or not chunks:
        raise RuntimeError("No valid points loaded from the input directory.")

    xyz_all = np.concatenate([c[0] for c in chunks], axis=0)
    int_all = np.concatenate([c[1] for c in chunks], axis=0)
    lbl_all = np.concatenate([c[2] for c in chunks], axis=0)
    rgb_all = np.concatenate([c[3] for c in chunks], axis=0)

    if voxel_size > 0.0:
        before = len(xyz_all)
        xyz_all, int_all, lbl_all, rgb_all = voxel_downsample_cloud(
            xyz_all, int_all, lbl_all, rgb_all, voxel_size=voxel_size
        )
        print(f"[Voxel] De-bunched: {before:,} -> {len(xyz_all):,} pts (voxel={voxel_size} m)")

    after_voxel = len(xyz_all)
    if enable_sor and len(xyz_all) > 2:
        inliers = statistical_outlier_removal(xyz_all, mean_k=sor_mean_k, std_dev_mul=sor_std_mul)
        xyz_all = xyz_all[inliers]
        int_all = int_all[inliers]
        lbl_all = lbl_all[inliers]
        rgb_all = rgb_all[inliers]
        print(
            f"[SOR] Outliers removed: {after_voxel:,} -> {len(xyz_all):,} pts "
            f"(removed {after_voxel - len(xyz_all):,}, mean_k={sor_mean_k}, std_mul={sor_std_mul})"
        )

    after_sor = len(xyz_all)
    if collapse_layers and len(xyz_all) > 1:
        eff_cell = max(float(layer_cell_size), float(voxel_size))
        xyz_all, int_all, lbl_all, rgb_all = collapse_multiple_layers(
            xyz_all,
            int_all,
            lbl_all,
            rgb_all,
            xy_cell_size=eff_cell,
            layer_gap=layer_gap,
            max_layer_thickness=max_layer_thickness,
        )
        print(
            f"[Layers] Collapsed duplicate horizontal layers: {after_sor:,} -> {len(xyz_all):,} pts "
            f"(cell={eff_cell:.2f} m, max_thickness={max_layer_thickness:.2f} m)"
        )

    with PointCloudStreamWriter(output_path) as writer:
        writer.write_chunk(xyz_all, int_all, lbl_all, rgb_all)
        final_count = writer.count

    print(f"[Clean] Saved single cleaned cloud: {output_path} ({raw_points:,} raw -> {final_count:,} final pts)")
    return {
        "output_point_cloud": str(output_path),
        "files_used": files_used,
        "raw_points": int(raw_points),
        "after_voxel_points": int(after_voxel),
        "after_sor_points": int(after_sor),
        "final_points": int(final_count),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--lidar-dir",
        "--input-dir",
        dest="lidar_dir",
        type=Path,
        required=True,
        help="Directory of .pcd or .ply LiDAR point clouds.",
    )
    ap.add_argument("--output", type=Path, required=True, help="Output path (.pcd or .ply) for the single cleaned point cloud.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional dataset root (gps/, imu/) to stitch raw sensor scans into ENU.")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--urdf", type=Path, default=None, help="Rover .urdf file (used when --data-dir is specified).")
    src.add_argument("--tf-dir", type=Path, default=None, help="Legacy tf/ directory (used when --data-dir is specified).")
    ap.add_argument("--stride", type=int, default=1, help="Process every N-th file.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional cap on processed files.")
    ap.add_argument("--min-range", type=float, default=1.5, help="Min LiDAR range (m) when aligning raw scans.")
    ap.add_argument("--max-range", type=float, default=35.0, help="Max LiDAR range (m) when aligning raw scans.")
    ap.add_argument("--z-min", type=float, default=None, help="Optional minimum Z filter (m).")
    ap.add_argument("--z-max", type=float, default=None, help="Optional maximum Z filter (m; default keeps full height).")
    ap.add_argument("--no-dyn-attitude", action="store_true", help="Disable IMU roll/pitch leveling when aligning raw scans.")
    ap.add_argument("--voxel-size", type=float, default=0.08, help="Voxel size (m) to remove bunched-up points (0 disables).")
    ap.add_argument("--sor-mean-k", type=int, default=50, help="Neighbor count K for Statistical Outlier Removal.")
    ap.add_argument("--sor-std-mul", type=float, default=1.0, help="Std-dev multiplier for Statistical Outlier Removal.")
    ap.add_argument("--no-sor", action="store_true", help="Disable Statistical Outlier Removal.")
    ap.add_argument("--layer-cell", type=float, default=0.15, help="2D XY cell size (m) for collapsing multi-layer flat surfaces.")
    ap.add_argument("--layer-gap", type=float, default=0.25, help="Vertical gap (m) separating stacked surfaces from higher objects.")
    ap.add_argument("--max-layer-thickness", type=float, default=0.40, help="Max vertical span (m) collapsed as a multi-layer surface (taller walls kept intact).")
    ap.add_argument("--no-collapse-layers", action="store_true", help="Disable multi-layer surface collapsing.")
    args = ap.parse_args()

    clean_and_merge_lidar_dir(
        lidar_dir=args.lidar_dir.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        data_dir=args.data_dir.expanduser().resolve() if args.data_dir else None,
        urdf_path=args.urdf.expanduser().resolve() if args.urdf else None,
        tf_dir=args.tf_dir.expanduser().resolve() if args.tf_dir else None,
        stride=args.stride,
        max_scans=args.max_scans,
        min_range=args.min_range,
        max_range=args.max_range,
        z_min=args.z_min,
        z_max=args.z_max,
        use_dyn_attitude=not args.no_dyn_attitude,
        voxel_size=args.voxel_size,
        enable_sor=not args.no_sor,
        sor_mean_k=args.sor_mean_k,
        sor_std_mul=args.sor_std_mul,
        collapse_layers=not args.no_collapse_layers,
        layer_cell_size=args.layer_cell,
        layer_gap=args.layer_gap,
        max_layer_thickness=args.max_layer_thickness,
    )


if __name__ == "__main__":
    main()
