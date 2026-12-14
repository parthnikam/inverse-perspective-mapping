"""Pure Inverse Perspective Mapping (IPM) projection, multi-camera accumulation, and styling."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import rot_x, rot_y, rot_z
from .types import CameraConfig, GeoGridSpec


def project_frame_ipm(
    cam_e: float,
    cam_n: float,
    yaw: float,
    roll: float,
    pitch: float,
    cfg: CameraConfig,
    res: float,
    fwd_min: float,
    fwd_max: float,
    lat_half: float,
    min_horizon_offset_px: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local BEV sample coordinates and image (u, v) mapping via ray-ground IPM.

    The local BEV sampling grid is oriented along the camera's horizontal optical axis
    (vehicle yaw + camera horizontal yaw in base_link), allowing arbitrary multi-camera
    yaw mounts (e.g., left/right angled cameras) to project cleanly onto the shared ENU grid.
    """
    n_fwd = int(round((fwd_max - fwd_min) / res))
    n_lat = int(round((2.0 * lat_half) / res))
    f_vals = np.linspace(fwd_min + 0.5 * res, fwd_max - 0.5 * res, n_fwd, dtype=np.float64)
    l_vals = np.linspace(-lat_half + 0.5 * res, lat_half - 0.5 * res, n_lat, dtype=np.float64)
    f_grid, l_grid = np.meshgrid(f_vals, l_vals, indexing="ij")

    cam_world_yaw = yaw + cfg.extrinsics.horizontal_yaw_in_base()
    cy_c, sy_c = math.cos(cam_world_yaw), math.sin(cam_world_yaw)
    world_e = cam_e + cy_c * f_grid - sy_c * l_grid
    world_n = cam_n + sy_c * f_grid + cy_c * l_grid

    r_world_opt = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll) @ cfg.extrinsics.effective_r_base_opt()
    dx_w = world_e - cam_e
    dy_w = world_n - cam_n
    dz_w = np.full_like(dx_w, -cfg.height_above_ground)

    r_opt_world = r_world_opt.T
    x_opt = r_opt_world[0, 0] * dx_w + r_opt_world[0, 1] * dy_w + r_opt_world[0, 2] * dz_w
    y_opt = r_opt_world[1, 0] * dx_w + r_opt_world[1, 1] * dy_w + r_opt_world[1, 2] * dz_w
    z_opt = r_opt_world[2, 0] * dx_w + r_opt_world[2, 1] * dy_w + r_opt_world[2, 2] * dz_w

    valid = z_opt > 0.5
    z_safe = np.where(valid, z_opt, 1.0)
    u = cfg.fx * (x_opt / z_safe) + cfg.cx
    v = cfg.fy * (y_opt / z_safe) + cfg.cy

    # Keep rays at least `min_horizon_offset_px` below the true world horizon
    # (reduces to `v >= cy + min_horizon_offset_px` when camera pitch/roll are zero).
    min_slope = abs(float(r_world_opt[2, 1])) * (min_horizon_offset_px / cfg.fy)
    valid &= (cfg.height_above_ground / z_safe) >= min_slope
    valid &= (u >= 0.0) & (u <= cfg.width - 1.0) & (v >= 0.0) & (v <= cfg.height - 1.0)
    weights = 1.0 / (1.0 + (f_grid / 5.5) ** 3)
    return u.astype(np.float32), v.astype(np.float32), world_e, world_n, weights.astype(np.float32), valid


def camera_enu_position(
    gps_e: float,
    gps_n: float,
    yaw: float,
    cfg: CameraConfig,
) -> tuple[float, float]:
    """Compute camera (east, north) from GPS (east, north), vehicle yaw, and lever arm."""
    cy_w, sy_w = math.cos(yaw), math.sin(yaw)
    cam_e = gps_e + cy_w * cfg.gps_to_cam_fwd - sy_w * cfg.gps_to_cam_left
    cam_n = gps_n + sy_w * cfg.gps_to_cam_fwd + cy_w * cfg.gps_to_cam_left
    return cam_e, cam_n


class IPMGridAccumulator:
    """Accumulates distance-weighted road probabilities from any number of cameras in ENU."""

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
        self.hits = np.zeros((self.n_rows, self.n_cols), dtype=np.float32)
        self.seen = np.zeros((self.n_rows, self.n_cols), dtype=np.float32)

    def add_observation(
        self,
        mask_u8: np.ndarray,
        pose: tuple[float, float, float, float, float],
        cfg: CameraConfig,
        fwd_min: float,
        fwd_max: float,
        lat_half: float,
        use_dyn_attitude: bool = True,
    ) -> tuple[int, int]:
        """Project one binary/grayscale mask into the ENU accumulator and return camera (row, col)."""
        gps_e, gps_n, yaw, dyn_roll, dyn_pitch = pose
        if not use_dyn_attitude:
            dyn_roll, dyn_pitch = 0.0, 0.0

        cam_e, cam_n = camera_enu_position(gps_e, gps_n, yaw, cfg)
        u, v, we, wn, weights, valid = project_frame_ipm(
            cam_e, cam_n, yaw, dyn_roll, dyn_pitch, cfg, self.resolution, fwd_min, fwd_max, lat_half
        )
        sampled = cv2.remap(mask_u8, u, v, cv2.INTER_NEAREST, borderValue=0) >= 127

        cols = np.rint((we - self.e_min) / self.resolution).astype(np.int64)
        rows = np.rint((self.n_max - wn) / self.resolution).astype(np.int64)
        inside = valid & (rows >= 0) & (rows < self.n_rows) & (cols >= 0) & (cols < self.n_cols)

        if np.any(inside):
            flat_idx = (rows[inside] * self.n_cols + cols[inside]).astype(np.int64)
            w_inside = weights[inside]
            np.add.at(self.seen.reshape(-1), flat_idx, w_inside)
            np.add.at(self.hits.reshape(-1), flat_idx, sampled[inside].astype(np.float32) * w_inside)

        cam_r = int(round((self.n_max - cam_n) / self.resolution))
        cam_c = int(round((cam_e - self.e_min) / self.resolution))
        return cam_r, cam_c

    def crop_observed(self, pad_px: int = 20) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Return (prob_crop, seen_crop, r0, c0) tightly bounding observed cells."""
        nz_r, nz_c = np.nonzero(self.seen > 0.0)
        if len(nz_r) == 0:
            raise RuntimeError("No IPM cells were observed.")
        prob = np.divide(self.hits, self.seen, out=np.zeros_like(self.hits), where=self.seen > 0.0)
        r0 = max(0, int(nz_r.min()) - pad_px)
        r1 = min(self.n_rows, int(nz_r.max()) + pad_px + 1)
        c0 = max(0, int(nz_c.min()) - pad_px)
        c1 = min(self.n_cols, int(nz_c.max()) + pad_px + 1)
        return prob[r0:r1, c0:c1], self.seen[r0:r1, c0:c1], r0, c0

    def grid_spec_for_crop(self, r0: int, c0: int, pad_out: int, height_px: int, width_px: int) -> GeoGridSpec:
        return GeoGridSpec(
            east_min_m=float(self.e_min + (c0 - pad_out) * self.resolution),
            north_max_m=float(self.n_max - (r0 - pad_out) * self.resolution),
            resolution_m_per_px=self.resolution,
            height_px=height_px,
            width_px=width_px,
        )


def stylize_green_black(
    prob: np.ndarray,
    seen: np.ndarray,
    prob_threshold: float = 0.40,
    close_m: float = 2.0,
    edge_sigma_px: float = 4.0,
    padding_px: int = 80,
    resolution_m: float = 0.05,
    green_rgb: tuple[int, int, int] = (34, 197, 94),
) -> np.ndarray:
    """Render a crisp video-game-style green road on a solid black background."""
    road = ((prob >= prob_threshold) & (seen > 0.0)).astype(np.uint8) * 255

    nlab, labels, stats, _ = cv2.connectedComponentsWithStats((road > 0).astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(road)
    min_area = max(16, int(round(4.0 / (resolution_m ** 2))))
    for lab in range(1, nlab):
        if stats[lab, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lab] = 255

    if padding_px > 0:
        cleaned = cv2.copyMakeBorder(
            cleaned, padding_px, padding_px, padding_px, padding_px, cv2.BORDER_CONSTANT, value=0
        )

    close_k = int(round(close_m / resolution_m)) | 1
    if close_k >= 3:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        )

    open_k = max(3, int(round(0.25 / resolution_m)) | 1)
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    )

    return _render_green_black(cleaned, edge_sigma_px=edge_sigma_px, green_rgb=green_rgb)


def _render_green_black(
    cleaned_u8: np.ndarray,
    edge_sigma_px: float = 4.0,
    green_rgb: tuple[int, int, int] = (34, 197, 94),
) -> np.ndarray:
    """Apply optional edge anti-aliasing and render a binary mask as green-on-black BGR."""
    if edge_sigma_px > 0:
        alpha = cv2.GaussianBlur(cleaned_u8, (0, 0), edge_sigma_px, borderType=cv2.BORDER_REPLICATE)
        alpha_f = np.clip((alpha.astype(np.float32) - 95.0) / (165.0 - 95.0), 0.0, 1.0)
    else:
        alpha_f = (cleaned_u8 > 127).astype(np.float32)

    out_bgr = np.zeros((cleaned_u8.shape[0], cleaned_u8.shape[1], 3), dtype=np.uint8)
    green_bgr = np.array([green_rgb[2], green_rgb[1], green_rgb[0]], dtype=np.float32)
    out_bgr[:, :, :] = np.rint(alpha_f[:, :, None] * green_bgr[None, None, :]).astype(np.uint8)
    return out_bgr


def zhang_suen_thinning(binary_u8: np.ndarray) -> np.ndarray:
    """Compute a 1-pixel-wide 8-connected morphological skeleton via vectorized Zhang-Suen thinning."""
    img = (binary_u8 > 0).astype(np.uint8)
    nz_r, nz_c = np.nonzero(img)
    if len(nz_r) == 0:
        return img

    r0 = max(0, int(nz_r.min()) - 1)
    r1 = min(img.shape[0], int(nz_r.max()) + 2)
    c0 = max(0, int(nz_c.min()) - 1)
    c1 = min(img.shape[1], int(nz_c.max()) + 2)
    sub = np.pad(img[r0:r1, c0:c1], 1, mode="constant", constant_values=0)

    def _thin_step(m: np.ndarray, step_num: int) -> np.ndarray:
        p2, p3, p4 = m[:-2, 1:-1], m[:-2, 2:], m[1:-1, 2:]
        p5, p6, p7 = m[2:, 2:], m[2:, 1:-1], m[2:, :-2]
        p8, p9 = m[1:-1, :-2], m[:-2, :-2]
        center = m[1:-1, 1:-1]
        nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        trans = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )
        if step_num == 0:
            cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
        else:
            cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
        return (center == 1) & (nb >= 2) & (nb <= 6) & (trans == 1) & cond

    while True:
        changed = False
        for step_num in (0, 1):
            rm = _thin_step(sub, step_num)
            if np.any(rm):
                sub[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            break

    out = np.zeros_like(img)
    out[r0:r1, c0:c1] = sub[1:-1, 1:-1]
    return out


def uniform_width_road_mask(road_mask_u8: np.ndarray) -> tuple[np.ndarray, float]:
    """Measure average road width along its skeleton and reconstruct a constant-width binary mask."""
    binary = (road_mask_u8 > 0).astype(np.uint8)
    if not np.any(binary):
        return np.zeros_like(road_mask_u8, dtype=np.uint8), 0.0

    skel = zhang_suen_thinning(binary)
    if not np.any(skel):
        return (binary * 255).astype(np.uint8), 0.0

    dist_to_edge = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    avg_width_px = float(2.0 * np.mean(dist_to_edge[skel > 0]))
    dist_to_skel = cv2.distanceTransform((skel == 0).astype(np.uint8), cv2.DIST_L2, 5)
    uniform_mask = np.where(dist_to_skel <= (0.5 * avg_width_px), np.uint8(255), np.uint8(0))
    return uniform_mask, avg_width_px


def clean_road_map_uniform_width(
    green_map_bgr: np.ndarray,
    *,
    edge_sigma_px: float = 4.0,
    green_rgb: tuple[int, int, int] = (34, 197, 94),
    road_alpha_threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Create a cleaned green-on-black road map with uniform width equal to the segmented road's average width."""
    alpha = np.clip(green_map_bgr[:, :, 1].astype(np.float32) / float(green_rgb[1]), 0.0, 1.0)
    road_mask = (alpha >= road_alpha_threshold).astype(np.uint8) * 255
    uniform_mask, avg_width_px = uniform_width_road_mask(road_mask)
    cleaned_bgr = _render_green_black(uniform_mask, edge_sigma_px=edge_sigma_px, green_rgb=green_rgb)
    return cleaned_bgr, avg_width_px
