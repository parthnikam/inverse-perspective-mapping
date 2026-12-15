"""Pure LiDAR point-cloud transforms, ground estimation, top-down rendering, and segmentation."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import warnings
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
    """Fit local ground plane z = a*x + b*y + c near the vehicle, returning ok flag."""
    seed = pts_level[
        (pts_level[:, 0] > 1.8)
        & (pts_level[:, 0] < 12.0)
        & (np.abs(pts_level[:, 1]) < 3.0)
        & (pts_level[:, 2] > -2.5)
        & (pts_level[:, 2] < 0.6)
    ]
    r2 = pts_level[:, 0] ** 2 + pts_level[:, 1] ** 2
    if len(seed) < 20:
        seed = pts_level[(r2 < 25.0 ** 2) & (pts_level[:, 2] > -2.5) & (pts_level[:, 2] < 0.6)]
    if len(seed) < 20:
        return 0.0, 0.0, -1.65, False

    z0 = float(np.percentile(seed[:, 2], 15))
    cand = pts_level[(r2 < 22.0 ** 2) & (np.abs(pts_level[:, 1]) < 6.0) & (np.abs(pts_level[:, 2] - z0) < 0.25)]
    if len(cand) < 40:
        cand = pts_level[(r2 < 25.0 ** 2) & (np.abs(pts_level[:, 2] - z0) < 0.35)]
    if len(cand) < 40:
        return 0.0, 0.0, z0, False

    design = np.column_stack((cand[:, 0], cand[:, 1], np.ones(len(cand), dtype=np.float64)))
    coef, _, _, _ = np.linalg.lstsq(design, cand[:, 2], rcond=None)
    for thr in (0.10, 0.05):
        resid = np.abs(cand[:, 2] - design @ coef)
        inliers = resid < thr
        if int(inliers.sum()) >= 40:
            coef, _, _, _ = np.linalg.lstsq(design[inliers], cand[inliers, 2], rcond=None)

    if abs(coef[0]) > 0.16 or abs(coef[1]) > 0.16:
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


def inverted_cloth_simulation_ground(
    xyz: np.ndarray,
    *,
    cloth_resolution: float = 0.5,
    iterations: int = 180,
    rigidness: int = 2,
    gravity_step: float = 0.05,
    stiffness: float = 0.85,
    cloth_threshold: float = 0.14,
    void_bridge_m: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Detect ground points via Inverted Cloth Simulation Filter (Zhang et al. 2016)."""
    n_pts = len(xyz)
    if n_pts == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64), {"cloth_resolution_m": float(cloth_resolution), "iterations_run": 0}

    from scipy.ndimage import distance_transform_edt  # type: ignore

    x = xyz[:, 0].astype(np.float64, copy=False)
    y = xyz[:, 1].astype(np.float64, copy=False)
    z = xyz[:, 2].astype(np.float64, copy=False)

    res = max(float(cloth_resolution), 0.05)
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    span_x = max(x_max - x_min, res)
    span_y = max(y_max - y_min, res)

    max_nodes = 2_000_000
    n_cols = max(3, int(math.ceil(span_x / res)) + 1)
    n_rows = max(3, int(math.ceil(span_y / res)) + 1)
    if n_rows * n_cols > max_nodes:
        res = math.sqrt((span_x * span_y) / float(max_nodes))
        n_cols = max(3, int(math.ceil(span_x / res)) + 1)
        n_rows = max(3, int(math.ceil(span_y / res)) + 1)

    p_cols = np.clip(np.rint((x - x_min) / res).astype(np.int64), 0, n_cols - 1)
    p_rows = np.clip(np.rint((y_max - y) / res).astype(np.int64), 0, n_rows - 1)

    # Invert Z using robust per-cell 12th-percentile low surface so isolated sub-ground
    # LiDAR reflections do not drag the simulated cloth beneath true flat road asphalt.
    cell_id = p_rows * n_cols + p_cols
    order = np.lexsort((z, cell_id))
    uniq_cells, first_idx, counts = np.unique(cell_id[order], return_index=True, return_counts=True)
    pick_off = np.minimum(
        counts - 1,
        np.where(counts >= 5, np.maximum(1, (0.12 * counts).astype(np.int64)), 0),
    )
    cell_low_z = z[order][first_idx + pick_off]

    cell_max_zinv = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
    cell_max_zinv[uniq_cells // n_cols, uniq_cells % n_cols] = -cell_low_z
    has_surface = np.isfinite(cell_max_zinv)

    # Suppress isolated below-ground outlier pockets relative to 3x3 neighbor surface median
    padded_z = np.pad(np.where(has_surface, cell_max_zinv, np.nan), 1, mode="constant", constant_values=np.nan)
    nb_stack = np.stack([
        padded_z[:-2, :-2], padded_z[:-2, 1:-1], padded_z[:-2, 2:],
        padded_z[1:-1, :-2],                      padded_z[1:-1, 2:],
        padded_z[2:, :-2],  padded_z[2:, 1:-1],  padded_z[2:, 2:],
    ], axis=0)
    nb_count = np.sum(np.isfinite(nb_stack), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nb_med = np.nanmedian(nb_stack, axis=0)
    spike = has_surface & (nb_count >= 2) & (cell_max_zinv > nb_med + 0.18)
    if np.any(spike):
        has_surface = has_surface & ~spike
    if not np.any(has_surface):
        has_surface = np.isfinite(cell_max_zinv)

    dist_to_occ = distance_transform_edt(~has_surface) * res
    sim_mask = dist_to_occ <= float(void_bridge_m)

    z_inv_top = float(np.percentile(cell_max_zinv[has_surface], 99.5)) + 0.5
    H = np.full((n_rows, n_cols), z_inv_top, dtype=np.float64)
    H[has_surface] = np.maximum(H[has_surface], cell_max_zinv[has_surface])

    rigid = max(1, int(rigidness))
    stiff = float(np.clip(stiffness, 0.1, 1.0))
    grav = max(float(gravity_step), 0.01)

    iters_run = 0
    for it in range(max(1, int(iterations))):
        iters_run = it + 1
        H_prev = H.copy()

        # Gravity moves cloth downward in inverted space (-z_inv = +z_world)
        H[sim_mask] -= grav
        pinned = has_surface & (H <= cell_max_zinv)
        H[pinned] = cell_max_zinv[pinned]

        # Symmetric Jacobi spring relaxation over 4-connected neighbors
        for _ in range(rigid):
            hp = np.pad(H, 1, mode="edge")
            ap = np.pad(sim_mask | pinned, 1, mode="constant", constant_values=False)
            pp = np.pad(pinned, 1, mode="constant", constant_values=False)

            sum_force = np.zeros_like(H)
            weight_sum = np.zeros_like(H)
            for nb_h, nb_a, nb_p in (
                (hp[:-2, 1:-1], ap[:-2, 1:-1], pp[:-2, 1:-1]),
                (hp[2:, 1:-1], ap[2:, 1:-1], pp[2:, 1:-1]),
                (hp[1:-1, :-2], ap[1:-1, :-2], pp[1:-1, :-2]),
                (hp[1:-1, 2:], ap[1:-1, 2:], pp[1:-1, 2:]),
            ):
                active = nb_a
                w = np.where(nb_p, 1.0, 0.5) * active
                sum_force += w * (nb_h - H)
                weight_sum += w

            movable = sim_mask & ~pinned & (weight_sum > 0.0)
            H[movable] += stiff * (sum_force[movable] / np.maximum(weight_sum[movable], 1e-9))
            H[pinned] = cell_max_zinv[pinned]

        if (it + 1) % 20 == 0:
            if float(np.max(np.abs(H[sim_mask] - H_prev[sim_mask]))) < 1e-4:
                break

    cloth_z_grid = -H
    if not np.all(sim_mask):
        _, nearest = distance_transform_edt(~sim_mask, return_indices=True)
        cloth_z_grid = cloth_z_grid[nearest[0], nearest[1]]

    # Bilinear interpolation at exact LiDAR (x, y)
    r_f = np.clip((y_max - y) / res, 0.0, float(n_rows - 1))
    c_f = np.clip((x - x_min) / res, 0.0, float(n_cols - 1))
    r0 = np.clip(np.floor(r_f).astype(np.int64), 0, n_rows - 2)
    c0 = np.clip(np.floor(c_f).astype(np.int64), 0, n_cols - 2)
    dr = r_f - r0
    dc = c_f - c0

    cloth_z = (
        (1.0 - dr) * (1.0 - dc) * cloth_z_grid[r0, c0]
        + (1.0 - dr) * dc * cloth_z_grid[r0, c0 + 1]
        + dr * (1.0 - dc) * cloth_z_grid[r0 + 1, c0]
        + dr * dc * cloth_z_grid[r0 + 1, c0 + 1]
    )
    is_ground = np.abs(z - cloth_z) <= float(cloth_threshold)
    stats = {
        "cloth_resolution_m": float(res),
        "cloth_grid_shape": [int(n_rows), int(n_cols)],
        "iterations_run": int(iters_run),
        "csf_ground_points": int(is_ground.sum()),
    }
    return is_ground, cloth_z, stats


def _fit_plane_ransac(
    pts: np.ndarray,
    *,
    distance_threshold: float = 0.10,
    num_iterations: int = 200,
    min_normal_z: float = 0.85,
    rng: np.random.Generator | None = None,
    _descents_left: int = 2,
) -> tuple[np.ndarray, float] | None:
    """Fit ground-constrained plane n.x + d = 0 (||n||=1, n_z >= min_normal_z) via vectorized RANSAC + SVD."""
    m = len(pts)
    if m < 3:
        return None
    pts64 = np.asarray(pts, dtype=np.float64)

    if rng is None:
        rng = np.random.default_rng(42)

    # Subsample scoring buffer if huge tile so evaluation stays sub-millisecond
    if m > 12_000:
        stride = max(1, m // 12_000)
        score_pts = pts64[::stride]
    else:
        score_pts = pts64

    best_n: np.ndarray | None = None
    best_d = 0.0
    best_score = -1.0

    n_hyp = max(16, int(num_iterations))
    i0 = rng.integers(0, m, size=n_hyp)
    i1 = rng.integers(0, m, size=n_hyp)
    i2 = rng.integers(0, m, size=n_hyp)

    v1 = pts64[i1] - pts64[i0]
    v2 = pts64[i2] - pts64[i0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-8
    if np.any(valid):
        normals = normals[valid] / norms[valid, None]
        p0 = pts64[i0[valid]]
        flip = normals[:, 2] < 0.0
        if np.any(flip):
            normals[flip] = -normals[flip]

        horiz = normals[:, 2] >= float(min_normal_z)
        if np.any(horiz):
            normals = normals[horiz]
            p0 = p0[horiz]
            d_vals = -np.sum(normals * p0, axis=1)

            # Ground-aware MSAC score: weight each inlier by (1 - (d/thr)^2) so tight planar surfaces
            # beat thick oblique "bridge" planes spanning both road and sidewalk, while penalizing
            # planes with a dense slab of ground points below them.
            dists_signed = score_pts @ normals.T + d_vals[None, :]
            abs_dists = np.abs(dists_signed)
            thr = max(float(distance_threshold), 1e-3)
            inlier_mask = abs_dists <= thr
            inlier_weights = np.where(inlier_mask, 1.0 - (abs_dists / thr) ** 2, 0.0)
            below_mask = dists_signed < -(1.3 * thr)
            inlier_counts = np.sum(inlier_mask, axis=0).astype(np.float64)
            weighted_inliers = np.sum(inlier_weights, axis=0)
            below_counts = np.sum(below_mask, axis=0).astype(np.float64)
            msac_score = weighted_inliers - 0.85 * below_counts

            best_idx = int(np.argmax(msac_score))
            if inlier_counts[best_idx] >= 3:
                best_n = normals[best_idx]
                best_d = float(d_vals[best_idx])
                best_score = float(inlier_counts[best_idx])

    # Fallback: PCA/SVD least-squares fit on candidates if sampling missed valid triplets
    if best_n is None or best_score < 3:
        mean = pts64.mean(axis=0)
        centered = pts64 - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        n_pca = vt[-1]
        if n_pca[2] < 0.0:
            n_pca = -n_pca
        if n_pca[2] < float(min_normal_z):
            return None
        best_n = n_pca
        best_d = -float(np.dot(n_pca, mean))

    # Refine final plane via SVD on all consensus inliers
    inliers = np.abs(pts64 @ best_n + best_d) <= float(distance_threshold)
    if int(inliers.sum()) >= 3:
        in_pts = pts64[inliers]
        mean = in_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(in_pts - mean, full_matrices=False)
        n_ref = vt[-1]
        if n_ref[2] < 0.0:
            n_ref = -n_ref
        if n_ref[2] >= float(min_normal_z):
            best_n = n_ref
            best_d = -float(np.dot(n_ref, mean))

    # If a dense planar surface exists cleanly below this plane (e.g. a tile dominated by a raised
    # sidewalk alongside the lower road), descend once into those lower points (hill slope removed).
    if _descents_left > 0:
        below_full = (pts64 @ best_n + best_d) < -(1.3 * float(distance_threshold))
        min_support = max(20, int(0.28 * m))
        if int(below_full.sum()) >= min_support:
            lower = _fit_plane_ransac(
                pts64[below_full],
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                min_normal_z=min_normal_z,
                rng=rng,
                _descents_left=min(_descents_left - 1, 0),
            )
            if lower is not None:
                ln, ld = lower
                if int((np.abs(pts64 @ ln + ld) <= float(distance_threshold)).sum()) >= min_support:
                    return ln, ld

    return best_n, best_d


def tiled_ransac_ground_plane(
    xyz: np.ndarray,
    candidate_mask: np.ndarray | None = None,
    *,
    tile_size: float = 6.0,
    tile_pad: float | None = None,
    distance_threshold: float = 0.09,
    num_iterations: int = 200,
    min_normal_z: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit overlapping local RANSAC ground planes across spatial tiles and return inliers & plane Z."""
    n_pts = len(xyz)
    if n_pts == 0:
        return (
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            {"tiles_fitted": 0, "ransac_ground_points": 0},
        )

    pts64 = np.asarray(xyz, dtype=np.float64)
    cand = candidate_mask if candidate_mask is not None else np.ones(n_pts, dtype=bool)
    x_min, x_max = float(pts64[:, 0].min()), float(pts64[:, 0].max())
    y_min, y_max = float(pts64[:, 1].min()), float(pts64[:, 1].max())
    tsize = max(float(tile_size), 4.0)
    tpad = max(1.5, min(6.0, 0.35 * tsize)) if tile_pad is None else max(float(tile_pad), 0.0)

    rng = np.random.default_rng(42)
    z_plane = pts64[:, 2].copy()
    residual = np.full(n_pts, np.inf, dtype=np.float64)
    valid_plane = np.zeros(n_pts, dtype=bool)

    if (x_max - x_min) <= (tsize + tpad) and (y_max - y_min) <= (tsize + tpad):
        plane = _fit_plane_ransac(
            pts64[cand],
            distance_threshold=distance_threshold,
            num_iterations=num_iterations,
            min_normal_z=min_normal_z,
            rng=rng,
        )
        tiles_fitted = 0
        if plane is not None:
            n_vec, d_val = plane
            residual = np.abs(pts64 @ n_vec + d_val)
            z_plane = -(n_vec[0] * pts64[:, 0] + n_vec[1] * pts64[:, 1] + d_val) / n_vec[2]
            valid_plane[:] = True
            tiles_fitted = 1
        is_ground = valid_plane & (residual <= float(distance_threshold))
        return is_ground, z_plane, residual, {"tiles_fitted": tiles_fitted, "ransac_ground_points": int(is_ground.sum())}

    nx = max(1, int(math.ceil((x_max - x_min) / tsize)))
    ny = max(1, int(math.ceil((y_max - y_min) / tsize)))
    ix = np.clip(np.floor((pts64[:, 0] - x_min) / tsize).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((pts64[:, 1] - y_min) / tsize).astype(np.int64), 0, ny - 1)

    bucket_id = ix * ny + iy
    order = np.argsort(bucket_id, kind="mergesort")
    sorted_bids = bucket_id[order]
    uniq_bids, starts, counts = np.unique(sorted_bids, return_index=True, return_counts=True)
    bucket_slices = {int(b): order[s : s + c] for b, s, c in zip(uniq_bids, starts, counts)}

    cand_order = order[cand[order]]
    cand_bids = bucket_id[cand_order]
    u_cb, c_st, c_cnt = np.unique(cand_bids, return_index=True, return_counts=True)
    cand_slices = {int(b): cand_order[s : s + c] for b, s, c in zip(u_cb, c_st, c_cnt)}

    fitted_planes: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    pad_cells = max(1, int(math.ceil(tpad / tsize)))

    for bx in range(nx):
        for by in range(ny):
            bid = bx * ny + by
            if bid not in bucket_slices:
                continue
            x0 = x_min + bx * tsize - tpad
            x1 = x_min + (bx + 1) * tsize + tpad
            y0 = y_min + by * tsize - tpad
            y1 = y_min + (by + 1) * tsize + tpad

            cand_chunks: list[np.ndarray] = []
            for nb_x in range(max(0, bx - pad_cells), min(nx, bx + pad_cells + 1)):
                for nb_y in range(max(0, by - pad_cells), min(ny, by + pad_cells + 1)):
                    sub_idx = cand_slices.get(nb_x * ny + nb_y)
                    if sub_idx is not None:
                        cand_chunks.append(sub_idx)
            if not cand_chunks:
                continue
            nbr_idx = np.concatenate(cand_chunks)
            in_box = (
                (pts64[nbr_idx, 0] >= x0)
                & (pts64[nbr_idx, 0] <= x1)
                & (pts64[nbr_idx, 1] >= y0)
                & (pts64[nbr_idx, 1] <= y1)
            )
            box_idx = nbr_idx[in_box]
            if len(box_idx) < 12:
                continue

            plane = _fit_plane_ransac(
                pts64[box_idx],
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                min_normal_z=min_normal_z,
                rng=rng,
            )
            if plane is not None:
                fitted_planes[(bx, by)] = plane

    # Fallback: borrow nearest fitted tile plane for sparse fringe buckets
    fitted_keys = list(fitted_planes.keys())
    for bid, pt_idx in bucket_slices.items():
        bx, by = divmod(bid, ny)
        plane = fitted_planes.get((bx, by))
        if plane is None and fitted_keys:
            nearest_key = min(fitted_keys, key=lambda k: (k[0] - bx) ** 2 + (k[1] - by) ** 2)
            plane = fitted_planes[nearest_key]
        if plane is None:
            continue
        n_vec, d_val = plane
        p_b = pts64[pt_idx]
        residual[pt_idx] = np.abs(p_b @ n_vec + d_val)
        z_plane[pt_idx] = -(n_vec[0] * p_b[:, 0] + n_vec[1] * p_b[:, 1] + d_val) / n_vec[2]
        valid_plane[pt_idx] = True

    is_ground = valid_plane & (residual <= float(distance_threshold))
    stats = {
        "tiles_total": int(len(bucket_slices)),
        "tiles_fitted": int(len(fitted_planes)),
        "ransac_ground_points": int(is_ground.sum()),
    }
    return is_ground, z_plane, residual, stats


def segment_ground_ransac_csf(
    xyz: np.ndarray,
    *,
    cloth_resolution: float = 0.5,
    cloth_threshold: float = 0.14,
    cloth_rigidness: int = 2,
    cloth_iterations: int = 180,
    ransac_tile_size: float = 6.0,
    ransac_distance: float = 0.09,
    ransac_iterations: int = 200,
    min_normal_z: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Segment LiDAR ground points via Inverted Cloth Simulation + two-stage curb-resistant Tiled RANSAC."""
    is_csf, cloth_z, csf_stats = inverted_cloth_simulation_ground(
        xyz,
        cloth_resolution=cloth_resolution,
        iterations=cloth_iterations,
        rigidness=cloth_rigidness,
        cloth_threshold=cloth_threshold,
    )
    # Stage 1: broad curb-resistant datum fit spans road+sidewalk borders without bridging raised curbs.
    stage1_tile = max(float(ransac_tile_size), 14.0)
    _, pz1, _, s1_stats = tiled_ransac_ground_plane(
        xyz,
        candidate_mask=is_csf,
        tile_size=stage1_tile,
        tile_pad=0.5 * stage1_tile,
        distance_threshold=min(float(ransac_distance), 0.075),
        num_iterations=ransac_iterations,
        min_normal_z=min_normal_z,
    )
    if s1_stats["tiles_fitted"] > 0 and len(xyz) > 0:
        band = max(0.14, 1.5 * float(ransac_distance))
        near_road = is_csf & (np.abs(xyz[:, 2].astype(np.float64, copy=False) - pz1) <= band)
        cand_stage2 = near_road if int(near_road.sum()) >= 12 else is_csf
    else:
        cand_stage2 = is_csf

    # Stage 2: compact local tile refinement hugs gentle road crown and grade transitions.
    is_ransac, plane_z, _, ransac_stats = tiled_ransac_ground_plane(
        xyz,
        candidate_mask=cand_stage2,
        tile_size=ransac_tile_size,
        tile_pad=1.5 if float(ransac_tile_size) <= 10.0 else None,
        distance_threshold=ransac_distance,
        num_iterations=max(60, min(int(ransac_iterations), 120)) if cand_stage2 is not is_csf else ransac_iterations,
        min_normal_z=min_normal_z,
    )

    if ransac_stats["tiles_fitted"] > 0:
        is_ground = is_csf & is_ransac
        z_ref = plane_z
    else:
        is_ground = is_csf
        z_ref = cloth_z

    stats = {
        **csf_stats,
        **ransac_stats,
        "combined_ground_points": int(is_ground.sum()),
    }
    return is_ground, z_ref, stats


def colorize_ground_green_rest_blue(xyz: np.ndarray, is_ground_road: np.ndarray) -> np.ndarray:
    """Color intersected road-ground points green (#22C55E) and non-ground/non-road points blue."""
    n = len(xyz)
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)

    z = xyz[:, 2].astype(np.float64, copy=False)
    z_lo = float(np.percentile(z, 2.0))
    z_hi = float(np.percentile(z, 98.0))
    if z_hi - z_lo < 1e-3:
        t = np.full(n, 0.45, dtype=np.float64)
    else:
        t = np.clip((z - z_lo) / (z_hi - z_lo), 0.0, 1.0)

    # Dark blue at low elevation -> bright light blue at higher structures
    rgb = np.empty((n, 3), dtype=np.uint8)
    rgb[:, 0] = np.clip(np.rint(18.0 + 92.0 * t), 0, 255).astype(np.uint8)
    rgb[:, 1] = np.clip(np.rint(55.0 + 140.0 * t), 0, 255).astype(np.uint8)
    rgb[:, 2] = np.clip(np.rint(175.0 + 80.0 * t), 0, 255).astype(np.uint8)

    if np.any(is_ground_road):
        rgb[is_ground_road] = (34, 197, 94)
    return rgb
