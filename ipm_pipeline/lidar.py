"""Pure LiDAR point-cloud transforms, ground estimation, top-down rendering, and segmentation."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .geometry import Transform3D, rot_x, rot_y
from .types import GeoGridSpec


def transform_scan_to_level(
    pts_xyz: np.ndarray,
    T_base_lidar: Transform3D,
    gps_in_base: np.ndarray,
    dyn_roll: float,
    dyn_pitch: float,
) -> np.ndarray:
    """Transform LiDAR XYZ points into GPS-centered, IMU-leveled base_link coordinates."""
    pts_base = T_base_lidar.apply(pts_xyz)
    r_att = rot_y(dyn_pitch) @ rot_x(dyn_roll)
    return (r_att @ (pts_base - gps_in_base).T).T


def estimate_local_ground_z(pts_level: np.ndarray, fallback_z: float = -1.20) -> float:
    """Estimate scalar ground Z height near the vehicle ahead of the sensor."""
    near_g = pts_level[
        (pts_level[:, 0] > 2.0)
        & (pts_level[:, 0] < 10.0)
        & (np.abs(pts_level[:, 1]) < 3.0)
        & (pts_level[:, 2] > -2.5)
        & (pts_level[:, 2] < 0.0)
    ]
    return float(np.percentile(near_g[:, 2], 15)) if len(near_g) >= 20 else fallback_z


def fit_local_ground_plane_with_status(pts_level: np.ndarray) -> tuple[float, float, float, bool]:
    """Fit local ground plane z = a*x + b*y + c in leveled sensor coordinates, returning ok flag."""
    seed = pts_level[
        (pts_level[:, 0] > 2.0)
        & (pts_level[:, 0] < 14.0)
        & (np.abs(pts_level[:, 1]) < 3.0)
        & (pts_level[:, 2] > -2.5)
        & (pts_level[:, 2] < -0.05)
    ]
    r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
    if len(seed) < 20:
        seed = pts_level[(r2 < 25.0 ** 2) & (pts_level[:, 2] > -2.5) & (pts_level[:, 2] < 0.0)]
    if len(seed) < 20:
        return 0.0, 0.0, -1.65, False

    z0 = float(np.percentile(seed[:, 2], 25))
    cand = pts_level[(r2 < 25.0 ** 2) & (np.abs(pts_level[:, 2] - z0) < 0.35)]
    if len(cand) < 50:
        return 0.0, 0.0, z0, False

    design = np.column_stack((cand[:, 0], cand[:, 1], np.ones(len(cand), dtype=np.float64)))
    coef, _, _, _ = np.linalg.lstsq(design, cand[:, 2], rcond=None)
    resid = np.abs(cand[:, 2] - design @ coef)
    inliers = resid < 0.15
    if int(inliers.sum()) >= 50:
        coef, _, _, _ = np.linalg.lstsq(design[inliers], cand[inliers, 2], rcond=None)

    if abs(coef[0]) > 0.15 or abs(coef[1]) > 0.15:
        return 0.0, 0.0, z0, False
    return float(coef[0]), float(coef[1]), float(coef[2]), True


def fit_local_ground_plane(pts_level: np.ndarray) -> tuple[float, float, float]:
    """Fit local ground plane z = a*x + b*y + c in leveled sensor coordinates."""
    a, b, c, _ = fit_local_ground_plane_with_status(pts_level)
    return a, b, c


def level_points_to_enu(
    pts_level: np.ndarray,
    gps_east: float,
    gps_north: float,
    yaw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate leveled local (x, y) into world (east, north) coordinates."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    we = gps_east + cy * pts_level[:, 0] - sy * pts_level[:, 1]
    wn = gps_north + sy * pts_level[:, 0] + cy * pts_level[:, 1]
    return we, wn


class LidarGridAccumulator:
    """Accumulates LiDAR point counts, elevation, max height, and intensity in ENU."""

    def __init__(
        self,
        east_min: float,
        east_max: float,
        north_min: float,
        north_max: float,
        resolution: float,
    ) -> None:
        self.e_min = float(east_min)
        self.n_max = float(north_max)
        self.resolution = float(resolution)
        self.n_cols = int(math.ceil((east_max - east_min) / resolution))
        self.n_rows = int(math.ceil((north_max - north_min) / resolution))
        self.total_count = np.zeros((self.n_rows, self.n_cols), dtype=np.int32)
        self.elev_count = np.zeros((self.n_rows, self.n_cols), dtype=np.int32)
        self.max_z = np.full((self.n_rows, self.n_cols), -10.0, dtype=np.float32)
        self.intensity_sum = np.zeros((self.n_rows, self.n_cols), dtype=np.float32)

    def add_scan(
        self,
        we: np.ndarray,
        wn: np.ndarray,
        z_rel: np.ndarray,
        intensity: np.ndarray,
        elev_threshold_m: float = 0.15,
    ) -> int:
        cols = np.rint((we - self.e_min) / self.resolution).astype(np.int64)
        rows = np.rint((self.n_max - wn) / self.resolution).astype(np.int64)
        inside = (rows >= 0) & (rows < self.n_rows) & (cols >= 0) & (cols < self.n_cols)
        if not np.any(inside):
            return 0

        flat = (rows[inside] * self.n_cols + cols[inside]).astype(np.int64)
        z_in = z_rel[inside].astype(np.float32)
        inten_in = intensity[inside].astype(np.float32)

        np.add.at(self.total_count.reshape(-1), flat, 1)
        np.add.at(self.intensity_sum.reshape(-1), flat, inten_in)
        is_elev = z_in >= elev_threshold_m
        if np.any(is_elev):
            np.add.at(self.elev_count.reshape(-1), flat[is_elev], 1)
        np.maximum.at(self.max_z.reshape(-1), flat, z_in)
        return int(inside.sum())

    def render_cropped(self) -> tuple[np.ndarray, GeoGridSpec]:
        occ_r, occ_c = np.nonzero(self.total_count > 0)
        if len(occ_r) == 0:
            raise RuntimeError("No LiDAR points fell inside the ENU grid.")
        pad = max(10, int(round(1.5 / self.resolution)))
        r0 = max(0, int(occ_r.min()) - pad)
        r1 = min(self.n_rows, int(occ_r.max()) + pad + 1)
        c0 = max(0, int(occ_c.min()) - pad)
        c1 = min(self.n_cols, int(occ_c.max()) + pad + 1)

        bgr = render_lidar_topdown(
            self.total_count[r0:r1, c0:c1],
            self.elev_count[r0:r1, c0:c1],
            self.max_z[r0:r1, c0:c1],
            self.intensity_sum[r0:r1, c0:c1],
        )
        spec = GeoGridSpec(
            east_min_m=float(self.e_min + c0 * self.resolution),
            north_max_m=float(self.n_max - r0 * self.resolution),
            resolution_m_per_px=self.resolution,
            height_px=int(bgr.shape[0]),
            width_px=int(bgr.shape[1]),
        )
        return bgr, spec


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
        z_norm = np.clip((max_z - 0.12) / 5.0, 0.0, 1.0)
        z_u8 = np.rint(z_norm * 255.0).astype(np.uint8)
        turbo = cv2.applyColorMap(z_u8, cv2.COLORMAP_TURBO)
        img[elevated] = turbo[elevated]

    return img


def remap_raster_to_grid(
    src_bgr: np.ndarray,
    src_grid: GeoGridSpec,
    dst_grid: GeoGridSpec,
) -> np.ndarray:
    """Remap a georeferenced BGR image onto another ENU GeoGridSpec."""
    rows, cols = np.indices((dst_grid.height_px, dst_grid.width_px), dtype=np.float32)
    world_e = dst_grid.east_min_m + cols * dst_grid.resolution_m_per_px
    world_n = dst_grid.north_max_m - rows * dst_grid.resolution_m_per_px
    src_x = (world_e - src_grid.east_min_m) / src_grid.resolution_m_per_px
    src_y = (src_grid.north_max_m - world_n) / src_grid.resolution_m_per_px
    return cv2.remap(
        src_bgr,
        src_x.astype(np.float32),
        src_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def create_aligned_overlay(lidar_bgr: np.ndarray, aligned_ipm_bgr: np.ndarray) -> np.ndarray:
    """Blend the aligned green IPM road map over the top-down LiDAR map with a crisp boundary contour."""
    out = lidar_bgr.astype(np.float32)
    alpha = np.clip(aligned_ipm_bgr[:, :, 1].astype(np.float32) / 197.0, 0.0, 1.0)
    mask = alpha >= 0.5

    blend = 0.50 * out + 0.50 * aligned_ipm_bgr.astype(np.float32)
    road_fill = np.maximum(blend, np.array([18.0, 115.0, 48.0], dtype=np.float32))
    out[mask] = (1.0 - alpha[mask, None]) * out[mask] + alpha[mask, None] * road_fill[mask]

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    road_bin = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(road_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out_u8, contours, -1, (110, 255, 150), 1, cv2.LINE_AA)
    return out_u8


def extract_drivable_mask_from_ipm(ipm_bgr: np.ndarray, road_alpha_threshold: float = 0.5) -> np.ndarray:
    """Extract boolean drivable-area mask from green-on-black IPM image (target #22C55E -> G=197)."""
    alpha = np.clip(ipm_bgr[:, :, 1].astype(np.float32) / 197.0, 0.0, 1.0)
    return alpha >= road_alpha_threshold


def colorize_ground_points(is_ground_plane: np.ndarray) -> np.ndarray:
    """Assign RGB uint8 colors: green (#22C55E) for drivable ground plane, white for everything else."""
    rgb = np.full((len(is_ground_plane), 3), 255, dtype=np.uint8)
    if np.any(is_ground_plane):
        rgb[is_ground_plane] = (34, 197, 94)
    return rgb


def voxel_downsample_labeled(
    xyz: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    voxel_size: float,
    ground_label: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample labeled points by spatial voxel while preserving ground-plane majority labels."""
    if len(xyz) == 0 or voxel_size <= 0.0:
        is_gp = labels == ground_label
        return xyz, intensity, labels, colorize_ground_points(is_gp)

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
    v_rgb = colorize_ground_points(is_gp)
    return v_xyz, v_int, v_labels, v_rgb


def statistical_outlier_removal(
    xyz: np.ndarray,
    mean_k: int = 50,
    std_dev_mul: float = 1.0,
) -> np.ndarray:
    """Return boolean inlier mask via PCL-equivalent Statistical Outlier Removal (SOR)."""
    n_pts = len(xyz)
    if n_pts <= 2 or mean_k < 1:
        return np.ones(n_pts, dtype=bool)

    eff_k = min(int(mean_k), n_pts - 1)
    pts = np.asarray(xyz, dtype=np.float32)

    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(pts)
        mean_dists = np.empty(n_pts, dtype=np.float64)
        chunk_size = 500_000
        for start in range(0, n_pts, chunk_size):
            end = min(start + chunk_size, n_pts)
            dists, _ = tree.query(pts[start:end], k=eff_k + 1, workers=-1)
            mean_dists[start:end] = dists[:, 1:].mean(axis=1)

        mu = float(mean_dists.mean())
        sigma = float(mean_dists.std(ddof=1)) if n_pts > 1 else 0.0
        threshold = mu + float(std_dev_mul) * sigma
        return mean_dists <= threshold
    except ImportError:
        pcl_bin = shutil.which("pcl_outlier_removal")
        if pcl_bin is None:
            raise RuntimeError("Statistical Outlier Removal requires either scipy or pcl_outlier_removal.")

        from .io.pointcloud import PointCloudStreamWriter, load_labeled_pointcloud

        with tempfile.TemporaryDirectory() as tmp:
            in_pcd = Path(tmp) / "sor_in.pcd"
            out_pcd = Path(tmp) / "sor_out.pcd"
            idx_lbl = np.arange(n_pts, dtype=np.uint32)
            zeros_f = np.zeros(n_pts, dtype=np.float32)
            zeros_rgb = np.zeros((n_pts, 3), dtype=np.uint8)
            with PointCloudStreamWriter(in_pcd) as w:
                w.write_chunk(pts, zeros_f, idx_lbl, zeros_rgb)
            res = subprocess.run(
                [
                    pcl_bin,
                    str(in_pcd),
                    str(out_pcd),
                    "-method",
                    "statistical",
                    "-mean_k",
                    str(eff_k),
                    "-std_dev_mul",
                    str(float(std_dev_mul)),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not out_pcd.is_file():
                raise RuntimeError(f"pcl_outlier_removal failed: {res.stderr or res.stdout}")
            _, _, kept_idx, _ = load_labeled_pointcloud(out_pcd)
            mask = np.zeros(n_pts, dtype=bool)
            mask[kept_idx] = True
            return mask


def voxel_downsample_cloud(
    xyz: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample point cloud by spatial voxel while preserving intensity, labels, and RGB colors."""
    if len(xyz) == 0 or voxel_size <= 0.0:
        return xyz, intensity, labels, rgb

    voxel_idx = np.floor(xyz / voxel_size).astype(np.int64)
    keys = np.ascontiguousarray(voxel_idx).view(
        np.dtype((np.void, voxel_idx.dtype.itemsize * 3))
    ).ravel()
    _, first_idx, inv, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)

    counts_f = counts.astype(np.float64)
    vx = (np.bincount(inv, weights=xyz[:, 0]) / counts_f).astype(np.float32)
    vy = (np.bincount(inv, weights=xyz[:, 1]) / counts_f).astype(np.float32)
    vz = (np.bincount(inv, weights=xyz[:, 2]) / counts_f).astype(np.float32)
    v_xyz = np.column_stack((vx, vy, vz))
    v_int = (np.bincount(inv, weights=intensity) / counts_f).astype(np.float32)
    v_labels = labels[first_idx].astype(np.uint32, copy=False)
    v_r = np.rint(np.bincount(inv, weights=rgb[:, 0]) / counts_f).clip(0, 255).astype(np.uint8)
    v_g = np.rint(np.bincount(inv, weights=rgb[:, 1]) / counts_f).clip(0, 255).astype(np.uint8)
    v_b = np.rint(np.bincount(inv, weights=rgb[:, 2]) / counts_f).clip(0, 255).astype(np.uint8)
    v_rgb = np.column_stack((v_r, v_g, v_b))
    return v_xyz, v_int, v_labels, v_rgb


def collapse_multiple_layers(
    xyz: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    rgb: np.ndarray,
    *,
    xy_cell_size: float = 0.15,
    layer_gap: float = 0.25,
    max_layer_thickness: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse stacked horizontal point layers (e.g. doubled ground sheets) while keeping tall structures intact."""
    if len(xyz) <= 1 or xy_cell_size <= 0.0:
        return xyz, intensity, labels, rgb

    ix = np.floor(xyz[:, 0] / xy_cell_size).astype(np.int64)
    iy = np.floor(xyz[:, 1] / xy_cell_size).astype(np.int64)
    order = np.lexsort((xyz[:, 2], iy, ix))

    xyz_s = xyz[order]
    int_s = intensity[order]
    lbl_s = labels[order]
    rgb_s = rgb[order]
    ix_s, iy_s = ix[order], iy[order]

    same_cell = (ix_s[1:] == ix_s[:-1]) & (iy_s[1:] == iy_s[:-1])
    dz = xyz_s[1:, 2] - xyz_s[:-1, 2]
    new_cluster = np.empty(len(xyz_s), dtype=bool)
    new_cluster[0] = True
    new_cluster[1:] = (~same_cell) | (dz > layer_gap)

    starts = np.flatnonzero(new_cluster)
    counts = np.diff(np.append(starts, len(xyz_s)))
    z_min = np.minimum.reduceat(xyz_s[:, 2], starts)
    z_max = np.maximum.reduceat(xyz_s[:, 2], starts)
    thin = (counts > 1) & ((z_max - z_min) <= max_layer_thickness)

    if not np.any(thin):
        return xyz, intensity, labels, rgb

    cluster_ids = np.cumsum(new_cluster) - 1
    keep_verbatim = ~thin[cluster_ids]

    counts_thin = counts[thin].astype(np.float64)
    c_xyz = (np.add.reduceat(xyz_s.astype(np.float64), starts, axis=0)[thin] / counts_thin[:, None]).astype(np.float32)
    c_int = (np.add.reduceat(int_s.astype(np.float64), starts)[thin] / counts_thin).astype(np.float32)
    mid_idx = starts[thin] + (counts[thin] // 2)
    c_lbl = lbl_s[mid_idx]
    c_rgb = rgb_s[mid_idx]

    out_xyz = np.vstack((xyz_s[keep_verbatim], c_xyz)).astype(np.float32, copy=False)
    out_int = np.concatenate((int_s[keep_verbatim], c_int)).astype(np.float32, copy=False)
    out_lbl = np.concatenate((lbl_s[keep_verbatim], c_lbl)).astype(np.uint32, copy=False)
    out_rgb = np.vstack((rgb_s[keep_verbatim], c_rgb)).astype(np.uint8, copy=False)
    return out_xyz, out_int, out_lbl, out_rgb
