"""LiDAR point-cloud ENU aggregation, top-down rendering, and IPM overlay."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import load_velodyne_transform, rot_x, rot_y
from .fusion import FusedTrajectory, parse_timestamp_s


def load_pcd_xyzi(path: Path) -> np.ndarray:
    """Read binary or ASCII .pcd file and return Nx4 float32 (x, y, z, intensity)."""
    fields: list[str] = []
    sizes: list[int] = []
    counts: list[int] = []
    n_points = 0
    data_mode = "ascii"

    with path.open("rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("FIELDS"):
                fields = line.split()[1:]
            elif line.startswith("SIZE"):
                sizes = [int(v) for v in line.split()[1:]]
            elif line.startswith("COUNT"):
                counts = [int(v) for v in line.split()[1:]]
            elif line.startswith("POINTS"):
                n_points = int(line.split()[1])
            elif line.startswith("DATA"):
                data_mode = line.split()[1].lower()
                break

        if n_points == 0:
            return np.empty((0, 4), dtype=np.float32)

        n_cols = sum(counts) if counts else len(fields)
        if data_mode == "binary":
            stride = sum(s * c for s, c in zip(sizes, counts or [1] * len(sizes))) if sizes else n_cols * 4
            raw = f.read(n_points * stride)
            arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, n_cols)
        else:
            arr = np.loadtxt(f, dtype=np.float32).reshape(-1, n_cols)

    ix = fields.index("x") if "x" in fields else 0
    iy = fields.index("y") if "y" in fields else 1
    iz = fields.index("z") if "z" in fields else 2
    if "intensity" in fields:
        ii = fields.index("intensity")
        out = arr[:, [ix, iy, iz, ii]].astype(np.float32, copy=False)
    else:
        out = np.column_stack((arr[:, [ix, iy, iz]], np.ones(len(arr), dtype=np.float32)))
    return out[np.isfinite(out).all(axis=1)]


def render_lidar_topdown(
    total_count: np.ndarray,
    elev_count: np.ndarray,
    max_z: np.ndarray,
    intensity_sum: np.ndarray,
) -> np.ndarray:
    """Render a top-down BGR visualization separating ground density from elevated structure."""
    h, w = total_count.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)

    occupied = total_count > 0
    ground_only = occupied & (elev_count == 0)
    elevated = occupied & (elev_count > 0)

    if np.any(ground_only):
        dens = np.log1p(total_count[ground_only])
        dens_norm = np.clip(dens / max(float(np.percentile(dens, 98)), 1.0), 0.0, 1.0)
        mean_int = intensity_sum[ground_only] / np.maximum(total_count[ground_only], 1.0)
        int_norm = np.clip(mean_int / max(float(np.percentile(mean_int, 95)), 1.0), 0.0, 1.0)
        val = 38.0 + 48.0 * (0.65 * dens_norm + 0.35 * int_norm)
        g_u8 = np.clip(val, 0, 255).astype(np.uint8)
        img[ground_only, 0] = np.clip(g_u8 * 1.15, 0, 255).astype(np.uint8)
        img[ground_only, 1] = g_u8
        img[ground_only, 2] = np.clip(g_u8 * 0.90, 0, 255).astype(np.uint8)

    if np.any(elevated):
        z_norm = np.clip((max_z - 0.20) / 5.0, 0.0, 1.0)
        z_u8 = np.rint(z_norm * 255.0).astype(np.uint8)
        turbo = cv2.applyColorMap(z_u8, cv2.COLORMAP_TURBO)
        img[elevated] = turbo[elevated]

    return img


def remap_ipm_to_lidar_grid(
    ipm_img_path: Path,
    ipm_meta_path: Path,
    lidar_e_min: float,
    lidar_n_max: float,
    lidar_res: float,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """Remap the georeferenced green IPM road map onto the LiDAR ENU image grid."""
    ipm_bgr = cv2.imread(str(ipm_img_path), cv2.IMREAD_COLOR)
    if ipm_bgr is None:
        raise FileNotFoundError(f"Could not read IPM map: {ipm_img_path}")
    meta = json.loads(ipm_meta_path.read_text(encoding="utf-8"))
    ipm_res = float(meta["resolution_m_per_px"])
    ipm_e_min = float(meta["east_min_m"])
    ipm_n_max = float(meta["north_max_m"])

    h, w = out_shape
    rows, cols = np.indices((h, w), dtype=np.float32)
    world_e = lidar_e_min + cols * lidar_res
    world_n = lidar_n_max - rows * lidar_res
    src_x = (world_e - ipm_e_min) / ipm_res
    src_y = (ipm_n_max - world_n) / ipm_res
    return cv2.remap(
        ipm_bgr, src_x.astype(np.float32), src_y.astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def create_aligned_overlay(lidar_bgr: np.ndarray, aligned_ipm_bgr: np.ndarray) -> np.ndarray:
    """Blend the aligned green IPM road map over the top-down LiDAR map with a boundary contour."""
    out = lidar_bgr.astype(np.float32)
    alpha = np.clip(aligned_ipm_bgr[:, :, 1].astype(np.float32) / 197.0, 0.0, 1.0)
    mask = alpha > 0.05

    blend = 0.50 * out + 0.50 * aligned_ipm_bgr.astype(np.float32)
    road_fill = np.maximum(blend, np.array([18.0, 115.0, 48.0], dtype=np.float32))
    out[mask] = (1.0 - alpha[mask, None]) * out[mask] + alpha[mask, None] * road_fill[mask]

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    road_bin = (alpha >= 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(road_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out_u8, contours, -1, (110, 255, 150), 2, cv2.LINE_AA)
    return out_u8


def build_lidar_and_overlay(
    data_root: Path,
    traj: FusedTrajectory,
    ipm_map_path: Path,
    ipm_meta_path: Path,
    output_dir: Path | None = None,
    resolution: float = 0.05,
    min_range: float = 1.5,
    max_range: float = 35.0,
    stride: int = 1,
    max_scans: int | None = None,
    use_dyn_attitude: bool = True,
) -> tuple[Path, Path, Path, dict]:
    """Aggregate LiDAR scans in ENU, render the top-down map, and overlay the IPM road map."""
    out_dir = output_dir or data_root
    out_dir.mkdir(parents=True, exist_ok=True)

    r_bv, t_bv, gps_in_base = load_velodyne_transform(
        data_root / "tf" / "tf.csv", data_root / "tf" / "tf_static.csv"
    )
    pcds = sorted((data_root / "lidar").glob("*.pcd"))[::stride]
    if max_scans is not None:
        pcds = pcds[:max_scans]
    if not pcds:
        raise FileNotFoundError(f"No .pcd files found in {data_root / 'lidar'}")

    margin = max_range + 2.0
    e_min = float(traj.east.min() - margin)
    e_max = float(traj.east.max() + margin)
    n_min = float(traj.north.min() - margin)
    n_max = float(traj.north.max() + margin)

    n_cols = int(math.ceil((e_max - e_min) / resolution))
    n_rows = int(math.ceil((n_max - n_min) / resolution))

    total_count = np.zeros((n_rows, n_cols), dtype=np.int32)
    elev_count = np.zeros((n_rows, n_cols), dtype=np.int32)
    max_z = np.full((n_rows, n_cols), -10.0, dtype=np.float32)
    intensity_sum = np.zeros((n_rows, n_cols), dtype=np.float32)

    t_start = max(traj.t_gps[0], traj.t_imu[0])
    t_end = min(traj.t_gps[-1], traj.t_imu[-1])
    min_r2 = min_range ** 2
    max_r2 = max_range ** 2
    used = total_pts = 0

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

        near_g = pts_level[
            (pts_level[:, 0] > 2.0)
            & (pts_level[:, 0] < 10.0)
            & (np.abs(pts_level[:, 1]) < 3.0)
            & (pts_level[:, 2] > -2.5)
            & (pts_level[:, 2] < 0.0)
        ]
        ground_z = float(np.percentile(near_g[:, 2], 15)) if len(near_g) >= 20 else -1.20
        z_rel = pts_level[:, 2] - ground_z

        r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
        keep = (r2 >= min_r2) & (r2 <= max_r2) & (z_rel >= -0.5) & (z_rel <= 8.0)
        if not np.any(keep):
            continue

        pts_keep = pts_level[keep]
        z_keep = z_rel[keep]
        inten_keep = pts_xyzi[keep, 3]

        cy, sy = math.cos(yaw), math.sin(yaw)
        we = e + cy * pts_keep[:, 0] - sy * pts_keep[:, 1]
        wn = n + sy * pts_keep[:, 0] + cy * pts_keep[:, 1]

        cols = np.rint((we - e_min) / resolution).astype(np.int64)
        rows = np.rint((n_max - wn) / resolution).astype(np.int64)
        inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
        if not np.any(inside):
            continue

        flat = (rows[inside] * n_cols + cols[inside]).astype(np.int64)
        z_in = z_keep[inside].astype(np.float32)
        inten_in = inten_keep[inside].astype(np.float32)

        np.add.at(total_count.reshape(-1), flat, 1)
        np.add.at(intensity_sum.reshape(-1), flat, inten_in)
        is_elev = z_in >= 0.22
        if np.any(is_elev):
            np.add.at(elev_count.reshape(-1), flat[is_elev], 1)
        np.maximum.at(max_z.reshape(-1), flat, z_in)

        used += 1
        total_pts += int(inside.sum())
        if (idx + 1) % 300 == 0:
            print(f"[LiDAR] Processed {idx + 1}/{len(pcds)} scans ({total_pts:,} points)...")

    if used == 0:
        raise RuntimeError("No LiDAR scans overlapped GPS/IMU timestamps.")

    occ_r, occ_c = np.nonzero(total_count > 0)
    pad = max(10, int(round(1.5 / resolution)))
    r0, r1 = max(0, int(occ_r.min()) - pad), min(n_rows, int(occ_r.max()) + pad + 1)
    c0, c1 = max(0, int(occ_c.min()) - pad), min(n_cols, int(occ_c.max()) + pad + 1)

    lidar_bgr = render_lidar_topdown(
        total_count[r0:r1, c0:c1], elev_count[r0:r1, c0:c1], max_z[r0:r1, c0:c1], intensity_sum[r0:r1, c0:c1]
    )
    crop_e_min = float(e_min + c0 * resolution)
    crop_n_max = float(n_max - r0 * resolution)

    lidar_map_path = out_dir / "lidar_topdown_map.png"
    if not cv2.imwrite(str(lidar_map_path), lidar_bgr):
        raise RuntimeError(f"Failed to write {lidar_map_path}")

    aligned_ipm = remap_ipm_to_lidar_grid(
        ipm_map_path, ipm_meta_path, crop_e_min, crop_n_max, resolution, lidar_bgr.shape[:2]
    )
    overlay_bgr = create_aligned_overlay(lidar_bgr, aligned_ipm)
    overlay_path = out_dir / "lidar_ipm_overlay.png"
    if not cv2.imwrite(str(overlay_path), overlay_bgr):
        raise RuntimeError(f"Failed to write {overlay_path}")

    meta = {
        "lidar_topdown_map": str(lidar_map_path),
        "lidar_ipm_overlay": str(overlay_path),
        "width_px": int(lidar_bgr.shape[1]),
        "height_px": int(lidar_bgr.shape[0]),
        "resolution_m_per_px": resolution,
        "scans_used": used,
        "scans_total": len(pcds),
        "points_accumulated": total_pts,
        "origin_lla": list(traj.ref_lla),
        "east_min_m": crop_e_min,
        "north_max_m": crop_n_max,
    }
    meta_path = out_dir / "lidar_topdown_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[LiDAR] Done: {used}/{len(pcds)} scans ({total_pts:,} points) -> "
        f"{lidar_map_path.name} & {overlay_path.name} ({lidar_bgr.shape[1]}x{lidar_bgr.shape[0]})"
    )
    return lidar_map_path, overlay_path, meta_path, meta
