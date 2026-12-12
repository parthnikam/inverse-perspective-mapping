#!/usr/bin/env python3
"""Segment LiDAR point clouds using an aligned IPM drivable-area map and stitch into one file.

For each timestamped LiDAR scan (.pcd):
  1. Transforms points into the shared ENU frame via TF + fused GPS/IMU trajectory.
  2. Estimates local ground height per scan (matching ipm_pipeline.lidar_mapper).
  3. Overlays the georeferenced IPM drivable-area map onto the 3D points.
  4. Labels points that are both on the ground plane and inside the drivable area
     as ground plane (`label = 1`, colored green `#22C55E`; everything else `label = 0`, colored white).
  5. Stitches all segmented scans into one giant binary `.pcd` (or `.ply`) file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def _import_ipm_pipeline(ipm_dir: Optional[Path] = None):
    """Import trajectory, TF, and PCD helpers from ipm_pipeline."""
    if ipm_dir is not None:
        resolved = ipm_dir.expanduser().resolve()
        if str(resolved) not in sys.path:
            sys.path.insert(0, str(resolved))
    else:
        here = Path(__file__).resolve()
        for candidate in (
            here.parent,
            here.parents[1],
            here.parents[2] / "ipm",
        ):
            if (candidate / "ipm_pipeline").is_dir() and str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
                break

    try:
        from ipm_pipeline import (
            FusedTrajectory,
            load_pcd_xyzi,
            load_velodyne_transform,
            parse_timestamp_s,
            rot_x,
            rot_y,
        )
    except ImportError as exc:
        raise ImportError(
            "Could not import 'ipm_pipeline'. Pass --ipm-dir /path/to/ipm or add it to PYTHONPATH."
        ) from exc

    return FusedTrajectory, load_pcd_xyzi, load_velodyne_transform, parse_timestamp_s, rot_x, rot_y


def load_drivable_mask(
    ipm_map_path: Path,
    ipm_meta_path: Path,
    road_alpha_threshold: float = 0.5,
) -> Tuple[np.ndarray, float, float, float]:
    """Load georeferenced IPM road map and return (drivable_bool, east_min_m, north_max_m, res_m)."""
    ipm_bgr = cv2.imread(str(ipm_map_path), cv2.IMREAD_COLOR)
    if ipm_bgr is None:
        raise FileNotFoundError(f"Could not read IPM map: {ipm_map_path}")
    if not ipm_meta_path.is_file():
        raise FileNotFoundError(f"Could not find IPM metadata: {ipm_meta_path}")

    meta = json.loads(ipm_meta_path.read_text(encoding="utf-8"))
    res = float(meta["resolution_m_per_px"])
    e_min = float(meta["east_min_m"])
    n_max = float(meta["north_max_m"])

    # Green IPM road map encodes road confidence in the green channel (target #22C55E -> G=197).
    alpha = np.clip(ipm_bgr[:, :, 1].astype(np.float32) / 197.0, 0.0, 1.0)
    drivable = alpha >= road_alpha_threshold
    return drivable, e_min, n_max, res


def colorize_points(is_ground_plane: np.ndarray) -> np.ndarray:
    """Assign RGB uint8 colors: green (#22C55E) for drivable ground plane, white for everything else."""
    rgb = np.full((len(is_ground_plane), 3), 255, dtype=np.uint8)
    if np.any(is_ground_plane):
        rgb[is_ground_plane] = (34, 197, 94)
    return rgb


def fit_local_ground_plane(pts_level: np.ndarray) -> Tuple[float, float, float]:
    """Fit local ground plane z = a*x + b*y + c in leveled sensor coordinates."""
    seed = pts_level[
        (pts_level[:, 0] > 2.0)
        & (pts_level[:, 0] < 14.0)
        & (np.abs(pts_level[:, 1]) < 3.0)
        & (pts_level[:, 2] > -2.5)
        & (pts_level[:, 2] < -0.5)
    ]
    if len(seed) < 20:
        seed = pts_level[(pts_level[:, 2] > -2.5) & (pts_level[:, 2] < 0.0)]
    if len(seed) < 20:
        return 0.0, 0.0, -1.65

    z0 = float(np.percentile(seed[:, 2], 25))
    r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
    cand = pts_level[(r2 < 25.0 ** 2) & (np.abs(pts_level[:, 2] - z0) < 0.35)]
    if len(cand) < 50:
        return 0.0, 0.0, z0

    design = np.column_stack((cand[:, 0], cand[:, 1], np.ones(len(cand), dtype=np.float64)))
    coef, _, _, _ = np.linalg.lstsq(design, cand[:, 2], rcond=None)
    resid = np.abs(cand[:, 2] - design @ coef)
    inliers = resid < 0.15
    if int(inliers.sum()) >= 50:
        coef, _, _, _ = np.linalg.lstsq(design[inliers], cand[inliers, 2], rcond=None)

    if abs(coef[0]) > 0.15 or abs(coef[1]) > 0.15:
        return 0.0, 0.0, z0
    return float(coef[0]), float(coef[1]), float(coef[2])


def _pack_rgb_float32(rgb: np.ndarray) -> np.ndarray:
    """Pack Nx3 uint8 RGB into PCL-compatible float32 (0x00RRGGBB bits)."""
    rgb_u32 = (
        (rgb[:, 0].astype(np.uint32) << 16)
        | (rgb[:, 1].astype(np.uint32) << 8)
        | rgb[:, 2].astype(np.uint32)
    )
    return np.frombuffer(rgb_u32.tobytes(), dtype=np.float32).copy()


class PointCloudStreamWriter:
    """Stream chunks of labeled 3D points into a binary .pcd or .ply file."""

    _PCD_DTYPE = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("label", "<u4"),
        ("rgb", "<f4"),
    ])

    _PLY_DTYPE = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("label", "<i4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ])

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.ext = output_path.suffix.lower()
        if self.ext not in (".pcd", ".ply"):
            raise ValueError(f"Unsupported output extension '{self.ext}'; use .pcd or .ply.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.output_path.open("wb")
        self.count = 0
        self._write_header(0)

    def _build_header(self, count: int) -> bytes:
        if self.ext == ".pcd":
            return (
                "# .PCD v0.7 - Point Cloud Data file format\n"
                "VERSION 0.7\n"
                "FIELDS x y z intensity label rgb\n"
                "SIZE 4 4 4 4 4 4\n"
                "TYPE F F F F U F\n"
                "COUNT 1 1 1 1 1 1\n"
                f"WIDTH {count:012d}\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                f"POINTS {count:012d}\n"
                "DATA binary\n"
            ).encode("ascii")

        return (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {count:012d}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float intensity\n"
            "property int label\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")

    def _write_header(self, count: int) -> None:
        self._file.seek(0)
        self._file.write(self._build_header(count))

    def write_chunk(
        self,
        xyz: np.ndarray,
        intensity: np.ndarray,
        labels: np.ndarray,
        rgb: np.ndarray,
    ) -> None:
        n = len(xyz)
        if n == 0:
            return

        if self.ext == ".pcd":
            arr = np.empty(n, dtype=self._PCD_DTYPE)
            arr["x"] = xyz[:, 0].astype(np.float32, copy=False)
            arr["y"] = xyz[:, 1].astype(np.float32, copy=False)
            arr["z"] = xyz[:, 2].astype(np.float32, copy=False)
            arr["intensity"] = intensity.astype(np.float32, copy=False)
            arr["label"] = labels.astype(np.uint32, copy=False)
            arr["rgb"] = _pack_rgb_float32(rgb)
        else:
            arr = np.empty(n, dtype=self._PLY_DTYPE)
            arr["x"] = xyz[:, 0].astype(np.float32, copy=False)
            arr["y"] = xyz[:, 1].astype(np.float32, copy=False)
            arr["z"] = xyz[:, 2].astype(np.float32, copy=False)
            arr["intensity"] = intensity.astype(np.float32, copy=False)
            arr["label"] = labels.astype(np.int32, copy=False)
            arr["red"] = rgb[:, 0]
            arr["green"] = rgb[:, 1]
            arr["blue"] = rgb[:, 2]

        self._file.write(arr.tobytes())
        self.count += n

    def close(self) -> int:
        if not self._file.closed:
            self._write_header(self.count)
            self._file.close()
        return self.count

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def voxel_downsample_labeled(
    xyz: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    voxel_size: float,
    ground_label: int,
    ground_z_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample labeled points by spatial voxel while preserving ground-plane majority labels."""
    if len(xyz) == 0 or voxel_size <= 0.0:
        is_gp = labels == ground_label
        return xyz, intensity, labels, colorize_points(is_gp)

    voxel_idx = np.floor(xyz / voxel_size).astype(np.int64)
    keys = np.ascontiguousarray(voxel_idx).view(
        np.dtype((np.void, voxel_idx.dtype.itemsize * 3))
    ).ravel()
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)

    counts_f = counts.astype(np.float64)
    vx = (np.bincount(inv, weights=xyz[:, 0]) / counts_f).astype(np.float32)
    vy = (np.bincount(inv, weights=xyz[:, 1]) / counts_f).astype(np.float32)
    vz = (np.bincount(inv, weights=xyz[:, 2]) / counts_f).astype(np.float32)
    v_xyz = np.column_stack((vx, vy, vz))
    v_int = (np.bincount(inv, weights=intensity) / counts_f).astype(np.float32)

    gp_votes = np.bincount(inv, weights=(labels == ground_label).astype(np.float64))
    is_gp = gp_votes >= (0.5 * counts_f)
    v_labels = np.where(is_gp, ground_label, 0).astype(np.uint32)
    v_rgb = colorize_points(is_gp)
    return v_xyz, v_int, v_labels, v_rgb


def segment_and_stitch_pointclouds(
    data_root: Path,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_path: Path,
    ipm_dir: Optional[Path] = None,
    ground_only_path: Optional[Path] = None,
    per_scan_dir: Optional[Path] = None,
    min_range: float = 1.5,
    max_range: float = 35.0,
    z_min: float = -0.5,
    z_max: float = 8.0,
    ground_z_min: float = -0.5,
    ground_z_max: float = 0.30,
    road_alpha_threshold: float = 0.5,
    ground_label: int = 1,
    stride: int = 1,
    max_scans: Optional[int] = None,
    use_dyn_attitude: bool = True,
    voxel_size: float = 0.0,
) -> dict:
    """Segment LiDAR ground plane overlapping the IPM drivable area and stitch into one point cloud."""
    (
        FusedTrajectory,
        load_pcd_xyzi,
        load_velodyne_transform,
        parse_timestamp_s,
        rot_x,
        rot_y,
    ) = _import_ipm_pipeline(ipm_dir)

    drivable_mask, ipm_e_min, ipm_n_max, ipm_res = load_drivable_mask(
        ipm_map_path,
        ipm_meta_path,
        road_alpha_threshold=road_alpha_threshold,
    )
    ipm_h, ipm_w = drivable_mask.shape

    traj = FusedTrajectory(data_root / "gps" / "gps.csv", data_root / "imu" / "imu.csv")
    r_bv, t_bv, gps_in_base = load_velodyne_transform(
        data_root / "tf" / "tf.csv",
        data_root / "tf" / "tf_static.csv",
    )

    pcds = sorted((data_root / "lidar").glob("*.pcd"))[::stride]
    if max_scans is not None:
        pcds = pcds[:max_scans]
    if not pcds:
        raise FileNotFoundError(f"No .pcd files found in {data_root / 'lidar'}")

    if per_scan_dir is not None:
        per_scan_dir.mkdir(parents=True, exist_ok=True)

    t_start = max(traj.t_gps[0], traj.t_imu[0])
    t_end = min(traj.t_gps[-1], traj.t_imu[-1])
    min_r2 = min_range ** 2
    max_r2 = max_range ** 2

    scans_used = 0
    raw_points = 0
    raw_ground_points = 0

    # Buffer chunks when voxel downsampling so memory stays bounded on large sequences.
    buf_xyz: list[np.ndarray] = []
    buf_int: list[np.ndarray] = []
    buf_lbl: list[np.ndarray] = []
    buf_count = 0
    flush_threshold = 2_000_000

    downsampled_chunks: list[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _flush_voxel_buffer():
        nonlocal buf_count
        if not buf_xyz:
            return
        vx, vi, vl, _ = voxel_downsample_labeled(
            np.concatenate(buf_xyz, axis=0),
            np.concatenate(buf_int, axis=0),
            np.concatenate(buf_lbl, axis=0),
            voxel_size=voxel_size,
            ground_label=ground_label,
            ground_z_max=ground_z_max,
        )
        downsampled_chunks.append((vx, vi, vl))
        buf_xyz.clear()
        buf_int.clear()
        buf_lbl.clear()
        buf_count = 0

    stream_writer = PointCloudStreamWriter(output_path) if voxel_size <= 0.0 else None
    ground_writer = (
        PointCloudStreamWriter(ground_only_path)
        if (ground_only_path is not None and voxel_size <= 0.0)
        else None
    )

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

            pts_base = (r_bv @ pts_xyzi[:, :3].T).T + t_bv
            r_att = rot_y(dyn_pitch) @ rot_x(dyn_roll)
            pts_level = (r_att @ (pts_base - gps_in_base).T).T

            a_g, b_g, c_g = fit_local_ground_plane(pts_level)
            z_rel = pts_level[:, 2] - (a_g * pts_level[:, 0] + b_g * pts_level[:, 1] + c_g)

            r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
            keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= z_min) & (z_rel <= z_max)
            if not np.any(keep):
                continue

            pts_keep = pts_level[keep]
            z_keep = z_rel[keep].astype(np.float32)
            inten_keep = pts_xyzi[keep, 3].astype(np.float32)

            cy, sy = math.cos(yaw), math.sin(yaw)
            we = (e + cy * pts_keep[:, 0] - sy * pts_keep[:, 1]).astype(np.float32)
            wn = (n + sy * pts_keep[:, 0] + cy * pts_keep[:, 1]).astype(np.float32)
            xyz_world = np.column_stack((we, wn, z_keep))

            # Project world ENU points onto the georeferenced IPM drivable-area grid.
            cols = np.rint((we - ipm_e_min) / ipm_res).astype(np.int64)
            rows = np.rint((ipm_n_max - wn) / ipm_res).astype(np.int64)
            in_map = (rows >= 0) & (rows < ipm_h) & (cols >= 0) & (cols < ipm_w)

            in_drivable = np.zeros(len(we), dtype=bool)
            if np.any(in_map):
                in_drivable[in_map] = drivable_mask[rows[in_map], cols[in_map]]

            on_ground = (z_keep >= ground_z_min) & (z_keep <= ground_z_max)
            is_ground_plane = on_ground & in_drivable
            labels = np.where(is_ground_plane, ground_label, 0).astype(np.uint32)

            if per_scan_dir is not None or stream_writer is not None:
                rgb = colorize_points(is_ground_plane)

            if per_scan_dir is not None:
                scan_ext = output_path.suffix.lower()
                scan_out = per_scan_dir / f"{pcd_path.stem}{scan_ext}"
                with PointCloudStreamWriter(scan_out) as sw:
                    sw.write_chunk(xyz_world, inten_keep, labels, rgb)

            if stream_writer is not None:
                stream_writer.write_chunk(xyz_world, inten_keep, labels, rgb)
                if ground_writer is not None and np.any(is_ground_plane):
                    ground_writer.write_chunk(
                        xyz_world[is_ground_plane],
                        inten_keep[is_ground_plane],
                        labels[is_ground_plane],
                        rgb[is_ground_plane],
                    )
            else:
                buf_xyz.append(xyz_world)
                buf_int.append(inten_keep)
                buf_lbl.append(labels)
                buf_count += len(xyz_world)
                if buf_count >= flush_threshold:
                    _flush_voxel_buffer()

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
            _flush_voxel_buffer()
            final_xyz, final_int, final_lbl, final_rgb = voxel_downsample_labeled(
                np.concatenate([c[0] for c in downsampled_chunks], axis=0),
                np.concatenate([c[1] for c in downsampled_chunks], axis=0),
                np.concatenate([c[2] for c in downsampled_chunks], axis=0),
                voxel_size=voxel_size,
                ground_label=ground_label,
                ground_z_max=ground_z_max,
            )
            with PointCloudStreamWriter(output_path) as sw:
                sw.write_chunk(final_xyz, final_int, final_lbl, final_rgb)
                final_total = sw.count

            is_gp_final = final_lbl == ground_label
            final_ground = int(is_gp_final.sum())

            if ground_only_path is not None:
                with PointCloudStreamWriter(ground_only_path) as gw:
                    gw.write_chunk(
                        final_xyz[is_gp_final],
                        final_int[is_gp_final],
                        final_lbl[is_gp_final],
                        final_rgb[is_gp_final],
                    )
        else:
            final_total = stream_writer.close() if stream_writer is not None else raw_points
            final_ground = (
                ground_writer.close() if ground_writer is not None else raw_ground_points
            )
    finally:
        if stream_writer is not None:
            stream_writer.close()
        if ground_writer is not None:
            ground_writer.close()

    meta = {
        "output_point_cloud": str(output_path),
        "ground_only_point_cloud": str(ground_only_path) if ground_only_path else None,
        "per_scan_dir": str(per_scan_dir) if per_scan_dir else None,
        "ipm_map": str(ipm_map_path),
        "ipm_meta": str(ipm_meta_path),
        "scans_used": scans_used,
        "scans_total": len(pcds),
        "total_points": int(final_total),
        "ground_plane_points": int(final_ground),
        "non_ground_points": int(final_total - final_ground),
        "ground_label": int(ground_label),
        "non_ground_label": 0,
        "ground_z_min_m": ground_z_min,
        "ground_z_max_m": ground_z_max,
        "road_alpha_threshold": road_alpha_threshold,
        "voxel_size_m": voxel_size,
        "origin_lla": list(traj.ref_lla),
    }
    meta_out = output_path.with_name(f"{output_path.stem}_metadata.json")
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Segment] Saved stitched cloud: {output_path} "
        f"({final_total:,} total pts, {final_ground:,} ground-plane pts, "
        f"{final_total - final_ground:,} other pts)"
    )
    if ground_only_path is not None:
        print(f"[Segment] Saved ground-plane-only cloud: {ground_only_path} ({final_ground:,} pts)")
    print(f"[Segment] Metadata: {meta_out}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Segment LiDAR point clouds where ground-plane points overlap the green IPM "
            "drivable-area overlay and stitch all scans into one giant point cloud file."
        )
    )
    ap.add_argument(
        "data_root",
        nargs="?",
        type=Path,
        default=Path("/home/ceamthoragx/Downloads/NewCampusMap/campus_mavro_extract"),
        help="Dataset root containing lidar/, gps/, imu/, tf/, and IPM map files.",
    )
    ap.add_argument(
        "--ipm-dir",
        type=Path,
        default=None,
        help="Directory containing ipm_pipeline (auto-detected if adjacent to sam2).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output stitched point cloud path (.pcd or .ply; defaults to <data_root>/segmented_stitched_lidar.pcd).",
    )
    ap.add_argument(
        "--ground-only-output",
        type=Path,
        default=None,
        help="Optional output path (.pcd or .ply) containing only labeled ground-plane points.",
    )
    ap.add_argument(
        "--save-per-scan-dir",
        type=Path,
        default=None,
        help="Optional directory to also save each individually segmented scan.",
    )
    ap.add_argument("--ipm-map", type=Path, default=None, help="Path to green IPM road map PNG.")
    ap.add_argument("--ipm-meta", type=Path, default=None, help="Path to IPM metadata JSON.")
    ap.add_argument("--min-range", type=float, default=1.5, help="Ignore LiDAR returns closer than this (m).")
    ap.add_argument("--max-range", type=float, default=35.0, help="Ignore LiDAR returns farther than this (m).")
    ap.add_argument("--z-min", type=float, default=-0.5, help="Minimum height relative to local ground (m).")
    ap.add_argument("--z-max", type=float, default=8.0, help="Maximum height relative to local ground (m).")
    ap.add_argument(
        "--ground-z-min",
        type=float,
        default=-0.5,
        help="Minimum height relative to local ground to count as ground plane (m).",
    )
    ap.add_argument(
        "--ground-z-max",
        type=float,
        default=0.30,
        help="Maximum height relative to local ground to count as ground plane (m).",
    )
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
    ap.add_argument("--stride", type=int, default=1, help="Process every N-th LiDAR scan.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional cap on processed LiDAR scans.")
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

    data_root = args.data_root.expanduser().resolve()
    output_path = (args.output or (data_root / "segmented_stitched_lidar.pcd")).expanduser().resolve()
    out_dir = output_path.parent

    ipm_map = args.ipm_map or (out_dir / "ipm_road_map_green.png")
    ipm_meta = args.ipm_meta or (out_dir / "ipm_road_map_metadata.json")
    if not ipm_map.is_file():
        ipm_map = data_root / "ipm_road_map_green.png"
        ipm_meta = data_root / "ipm_road_map_metadata.json"

    segment_and_stitch_pointclouds(
        data_root=data_root,
        ipm_map_path=ipm_map.expanduser().resolve(),
        ipm_meta_path=ipm_meta.expanduser().resolve(),
        output_path=output_path,
        ipm_dir=args.ipm_dir,
        ground_only_path=args.ground_only_output.expanduser().resolve() if args.ground_only_output else None,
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
    )


if __name__ == "__main__":
    main()
