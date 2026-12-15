"""Pure Inverse Perspective Mapping (IPM) projection, multi-camera accumulation, and styling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .geometry import rot_x, rot_y, rot_z
from .types import CameraConfig, GeoGridSpec


def detect_chassis_occlusion_mask(
    mask_paths: Sequence[Path],
    target_width: int,
    target_height: int,
    *,
    sample_count: int = 120,
    edge_dilate_px: int = 15,
) -> np.ndarray | None:
    """Detect stationary vehicle chassis/tire silhouette attached to bottom border across masks.

    Returns a boolean `(target_height, target_width)` validity mask (`True` = valid road/world,
    `False` = occluded vehicle chassis) so chassis pixels never vote as false non-road `0`.
    Returns `None` when no significant stationary bottom silhouette exists.
    """
    if not mask_paths or target_width <= 0 or target_height <= 0:
        return None

    n_total = len(mask_paths)
    if n_total > sample_count:
        idxs = np.linspace(0, n_total - 1, sample_count, dtype=int)
        sampled = [mask_paths[int(i)] for i in idxs]
    else:
        sampled = list(mask_paths)

    acc_freq = np.zeros((target_height, target_width), dtype=np.float32)
    count = 0
    for p in sampled:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if im.shape[1] != target_width or im.shape[0] != target_height:
            im = cv2.resize(im, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
        acc_freq += (im >= 127).astype(np.float32)
        count += 1

    if count < 5:
        return None

    freq = acc_freq / float(count)
    low_black = (freq <= 0.03).astype(np.uint8)
    low_black[: int(0.42 * target_height), :] = 0

    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(low_black, connectivity=8)
    chassis = np.zeros_like(low_black, dtype=np.uint8)
    for lab in range(1, nlab):
        top = int(stats[lab, cv2.CC_STAT_TOP])
        h_box = int(stats[lab, cv2.CC_STAT_HEIGHT])
        if top + h_box >= target_height - 2:
            chassis[labels == lab] = 255

    k = max(3, int(edge_dilate_px) | 1)
    chassis = cv2.dilate(chassis, np.ones((k, k), dtype=np.uint8)) > 127
    occ_frac = float(chassis.mean())
    if occ_frac < 0.01 or occ_frac > 0.65:
        return None
    return ~chassis


def _compute_ipm_uv_and_weights(
    dx_w: np.ndarray,
    dy_w: np.ndarray,
    yaw: float,
    roll: float,
    pitch: float,
    cfg: CameraConfig,
    *,
    min_horizon_offset_px: float = 12.0,
    max_gsd_m: float = 0.25,
    f_loc: np.ndarray | None = None,
    l_loc: np.ndarray | None = None,
    fwd_min: float = 0.0,
    fwd_max: float = 0.0,
    lat_half: float = 0.0,
    ground_plane_abc: tuple[float, float, float] | None = None,
    cam_in_base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ray-cast ENU offsets onto horizontal or LiDAR normal ground plane, returning (u, v, weight, valid)."""
    h = max(float(cfg.height_above_ground), 1e-3)
    if ground_plane_abc is not None:
        a_g, b_g, c_g = float(ground_plane_abc[0]), float(ground_plane_abc[1]), float(ground_plane_abc[2])
        cam_b = np.array([0.0, 0.0, h], dtype=np.float64) if cam_in_base is None else np.asarray(cam_in_base, dtype=np.float64)
        cy_w, sy_w = math.cos(yaw), math.sin(yaw)
        xb_rel = cy_w * dx_w + sy_w * dy_w
        yb_rel = -sy_w * dx_w + cy_w * dy_w
        dz_w: np.ndarray | float = a_g * (cam_b[0] + xb_rel) + b_g * (cam_b[1] + yb_rel) + c_g - cam_b[2]

        r_base_opt = cfg.extrinsics.effective_r_base_opt()
        r_world_opt = rot_z(yaw) @ r_base_opt
        r_opt_world = r_world_opt.T

        n_base = np.array([-a_g, -b_g, 1.0], dtype=np.float64)
        n_base /= max(float(np.linalg.norm(n_base)), 1e-12)
        n_opt = r_base_opt.T @ n_base
        h_perp: np.ndarray | float = np.maximum(
            -(n_base[0] * xb_rel + n_base[1] * yb_rel + n_base[2] * dz_w),
            0.15,
        )
    else:
        dz_w = -h
        r_world_opt = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll) @ cfg.extrinsics.effective_r_base_opt()
        r_opt_world = r_world_opt.T
        n_opt = r_opt_world[:, 2]
        h_perp = h

    x_opt = r_opt_world[0, 0] * dx_w + r_opt_world[0, 1] * dy_w + r_opt_world[0, 2] * dz_w
    y_opt = r_opt_world[1, 0] * dx_w + r_opt_world[1, 1] * dy_w + r_opt_world[1, 2] * dz_w
    z_opt = r_opt_world[2, 0] * dx_w + r_opt_world[2, 1] * dy_w + r_opt_world[2, 2] * dz_w

    valid = z_opt > 0.5
    z_safe = np.where(valid, z_opt, 1.0)
    rx = x_opt / z_safe
    ry = y_opt / z_safe
    u = cfg.fx * rx + cfg.cx
    v = cfg.fy * ry + cfg.cy

    min_slope = abs(float(r_world_opt[2, 1])) * (min_horizon_offset_px / cfg.fy)
    valid &= (h_perp / z_safe) >= min_slope

    border_px = min(4.0, 0.05 * min(float(cfg.width), float(cfg.height)))
    u_max = float(cfg.width) - 1.0 - border_px
    v_max = float(cfg.height) - 1.0 - border_px
    valid &= (u >= border_px) & (u <= u_max) & (v >= border_px) & (v <= v_max)

    # Exact ray-normal-plane Jacobian (meters on ground per image pixel)
    c_v = (z_safe * z_safe * float(n_opt[1])) / (h_perp * cfg.fy)
    gsd_v = np.sqrt((c_v * rx) ** 2 + (c_v * ry + z_safe / cfg.fy) ** 2 + c_v ** 2)
    c_u = (z_safe * z_safe * float(n_opt[0])) / (h_perp * cfg.fx)
    gsd_u = np.sqrt((c_u * rx + z_safe / cfg.fx) ** 2 + (c_u * ry) ** 2 + c_u ** 2)
    gsd = np.maximum(gsd_u, gsd_v)

    if max_gsd_m > 0.0:
        valid &= gsd <= max_gsd_m
        taper_gsd = np.clip((max_gsd_m - gsd) / max(0.30 * max_gsd_m, 1e-4), 0.0, 1.0)
    else:
        taper_gsd = 1.0

    taper_px = max(min(28.0, 0.1 * min(float(cfg.width), float(cfg.height))), 1.0)
    edge_dist = np.minimum(np.minimum(u - border_px, u_max - u), np.minimum(v - border_px, v_max - v))
    taper_img = np.clip(edge_dist / taper_px, 0.0, 1.0)

    taper = taper_img * taper_gsd
    if f_loc is not None and fwd_max > fwd_min:
        taper_fwd = np.clip((f_loc - fwd_min) / 0.5, 0.0, 1.0) * np.clip((fwd_max - f_loc) / 0.5, 0.0, 1.0)
        taper = taper * taper_fwd
    if l_loc is not None and lat_half > 0.0:
        taper_lat = np.clip((lat_half - np.abs(l_loc)) / 0.5, 0.0, 1.0)
        taper = taper * taper_lat

    # Smoothly favor sharp close views while retaining multi-frame blending across wide lanes
    w_gsd = 1.0 / (1.0 + (gsd / 0.09) ** 2)
    weights = np.where(valid, w_gsd * taper, 0.0)
    return u.astype(np.float32), v.astype(np.float32), weights.astype(np.float32), valid


def compute_motion_frame_weight(
    pose: tuple[float, float, float, float, float],
    prev_pose: tuple[float, float, float, float, float] | None,
) -> float:
    """Scale frame weight by displacement/turn so idling frames do not over-vote moving views."""
    if prev_pose is None:
        return 1.0
    dp = math.hypot(pose[0] - prev_pose[0], pose[1] - prev_pose[1])
    dyaw_deg = abs(math.degrees(math.atan2(math.sin(pose[2] - prev_pose[2]), math.cos(pose[2] - prev_pose[2]))))
    return float(np.clip(max(dp / 0.50, dyaw_deg / 5.0), 0.05, 1.0))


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
    max_gsd_m: float = 0.25,
    ground_plane_abc: tuple[float, float, float] | None = None,
    cam_in_base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local BEV sample coordinates and image (u, v) mapping via ray-ground IPM."""
    n_fwd = int(round((fwd_max - fwd_min) / res))
    n_lat = int(round((2.0 * lat_half) / res))
    f_vals = np.linspace(fwd_min + 0.5 * res, fwd_max - 0.5 * res, n_fwd, dtype=np.float64)
    l_vals = np.linspace(-lat_half + 0.5 * res, lat_half - 0.5 * res, n_lat, dtype=np.float64)
    f_grid, l_grid = np.meshgrid(f_vals, l_vals, indexing="ij")

    cam_world_yaw = yaw + cfg.extrinsics.horizontal_yaw_in_base()
    cy_c, sy_c = math.cos(cam_world_yaw), math.sin(cam_world_yaw)
    world_e = cam_e + cy_c * f_grid - sy_c * l_grid
    world_n = cam_n + sy_c * f_grid + cy_c * l_grid

    u, v, weights, valid = _compute_ipm_uv_and_weights(
        world_e - cam_e,
        world_n - cam_n,
        yaw,
        roll,
        pitch,
        cfg,
        min_horizon_offset_px=min_horizon_offset_px,
        max_gsd_m=max_gsd_m,
        f_loc=f_grid,
        l_loc=l_grid,
        fwd_min=fwd_min,
        fwd_max=fwd_max,
        lat_half=lat_half,
        ground_plane_abc=ground_plane_abc,
        cam_in_base=cam_in_base,
    )
    return u, v, world_e, world_n, weights, valid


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
    """Accumulates GSD-weighted road probabilities onto the ENU ground surface via ray-plane IPM."""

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
        max_gsd_m: float = 0.25,
        *,
        valid_mask_f32: np.ndarray | None = None,
        ground_plane_abc: tuple[float, float, float] | None = None,
        cam_in_base: np.ndarray | None = None,
        frame_weight: float = 1.0,
    ) -> tuple[int, int]:
        """Ray-cast one camera mask onto ENU grid cells (optionally via normal plane) and accumulate weights."""
        gps_e, gps_n, yaw, dyn_roll, dyn_pitch = pose
        if not use_dyn_attitude:
            dyn_roll, dyn_pitch = 0.0, 0.0

        cam_e, cam_n = camera_enu_position(gps_e, gps_n, yaw, cfg)
        cam_r = int(round((self.n_max - cam_n) / self.resolution))
        cam_c = int(round((cam_e - self.e_min) / self.resolution))

        cam_world_yaw = yaw + cfg.extrinsics.horizontal_yaw_in_base()
        cy_c, sy_c = math.cos(cam_world_yaw), math.sin(cam_world_yaw)
        corners_f = np.array([fwd_min, fwd_min, fwd_max, fwd_max], dtype=np.float64)
        corners_l = np.array([-lat_half, lat_half, -lat_half, lat_half], dtype=np.float64)
        ce = cam_e + cy_c * corners_f - sy_c * corners_l
        cn = cam_n + sy_c * corners_f + cy_c * corners_l

        c0 = max(0, int(math.floor((float(ce.min()) - self.e_min) / self.resolution)))
        c1 = min(self.n_cols, int(math.ceil((float(ce.max()) - self.e_min) / self.resolution)) + 1)
        r0 = max(0, int(math.floor((self.n_max - float(cn.max())) / self.resolution)))
        r1 = min(self.n_rows, int(math.ceil((self.n_max - float(cn.min())) / self.resolution)) + 1)
        if r1 <= r0 or c1 <= c0:
            return cam_r, cam_c

        cols_idx = np.arange(c0, c1, dtype=np.float64)
        rows_idx = np.arange(r0, r1, dtype=np.float64)
        dx_w = (self.e_min + cols_idx[None, :] * self.resolution) - cam_e
        dy_w = (self.n_max - rows_idx[:, None] * self.resolution) - cam_n
        f_loc = cy_c * dx_w + sy_c * dy_w
        l_loc = -sy_c * dx_w + cy_c * dy_w
        in_box = (f_loc >= fwd_min) & (f_loc <= fwd_max) & (np.abs(l_loc) <= lat_half)

        u, v, weights, valid = _compute_ipm_uv_and_weights(
            dx_w,
            dy_w,
            yaw,
            dyn_roll,
            dyn_pitch,
            cfg,
            max_gsd_m=max_gsd_m,
            f_loc=f_loc,
            l_loc=l_loc,
            fwd_min=fwd_min,
            fwd_max=fwd_max,
            lat_half=lat_half,
            ground_plane_abc=ground_plane_abc,
            cam_in_base=cam_in_base,
        )
        valid &= in_box
        if valid_mask_f32 is not None and np.any(valid):
            vm = cv2.remap(
                valid_mask_f32,
                u,
                v,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            valid &= vm > 0.5
        fw = np.float32(max(float(frame_weight), 0.0))
        weights = np.where(valid, weights * fw, np.float32(0.0))
        if not np.any(valid):
            return cam_r, cam_c

        mask_f = mask_u8.astype(np.float32) / np.float32(255.0)
        sampled = cv2.remap(
            mask_f,
            u,
            v,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        self.seen[r0:r1, c0:c1] += weights
        self.hits[r0:r1, c0:c1] += sampled * weights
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


def default_min_seen_weight(seen: np.ndarray) -> float:
    """Compute balanced minimum accumulated observation weight suppressing isolated far-horizon spikes."""
    pos_seen = seen[seen > 0.0]
    if len(pos_seen) == 0:
        return 0.0
    return min(0.22, 0.08 * float(np.median(pos_seen)))


def stylize_green_black(
    prob: np.ndarray,
    seen: np.ndarray,
    prob_threshold: float = 0.50,
    close_m: float = 0.25,
    edge_sigma_px: float = 0.0,
    padding_px: int = 80,
    resolution_m: float = 0.05,
    green_rgb: tuple[int, int, int] = (34, 197, 94),
    min_seen_weight: float | None = None,
    bridge_unseen_m: float = 1.6,
    trim_thin_m: float = 0.50,
) -> np.ndarray:
    """Render a continuous crisp green road map without spilling onto observed non-road pixels.

    First filters low-confidence isolated noise, trims needle-thin single-frame grazing spikes,
    and bridges small unseen blind spots (`seen <= eff_min_seen`, e.g. inter-frame 1 Hz wedges)
    while strictly blocking any growth into cells actually observed as non-road (`prob < threshold`).
    """
    eff_min_seen = default_min_seen_weight(seen) if min_seen_weight is None else float(min_seen_weight)

    thresh_seen = max(eff_min_seen, 0.0)
    road = ((prob >= prob_threshold) & (seen > thresh_seen)).astype(np.uint8) * 255
    known_non_road = (seen > thresh_seen) & (prob < prob_threshold)

    nlab, labels, stats, _ = cv2.connectedComponentsWithStats((road > 0).astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(road)
    min_area = max(16, int(round(4.0 / (resolution_m ** 2))))
    for lab in range(1, nlab):
        if stats[lab, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lab] = 255
    if not np.any(cleaned) and np.any(road):
        cleaned = road.copy()

    # Trim needle-thin isolated grazing spikes before unseen-gap bridging
    trim_k = int(round(trim_thin_m / resolution_m)) | 1 if trim_thin_m > 0.0 else 0
    if trim_k >= 3:
        opened = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (trim_k, trim_k))
        )
        if np.any(opened):
            cleaned = opened

    # Bridge unseen inter-frame blind wedges strictly inside `~known_non_road`
    bridge_k = int(round(bridge_unseen_m / resolution_m)) | 1 if bridge_unseen_m > 0.0 else 0
    if bridge_k >= 3:
        closed_bridge = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k))
        )
        can_fill = (~known_non_road) & (closed_bridge > 127)
        cleaned[can_fill] = 255

    if padding_px > 0:
        cleaned = cv2.copyMakeBorder(
            cleaned, padding_px, padding_px, padding_px, padding_px, cv2.BORDER_CONSTANT, value=0
        )

    close_k = int(round(close_m / resolution_m)) | 1 if close_m > 0.0 else 0
    if close_k >= 3:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        )

    open_k = max(3, int(round(0.25 / resolution_m)) | 1)
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    )

    if edge_sigma_px > 0:
        alpha = cv2.GaussianBlur(cleaned, (0, 0), edge_sigma_px, borderType=cv2.BORDER_REPLICATE)
        alpha_f = np.clip((alpha.astype(np.float32) - 95.0) / (165.0 - 95.0), 0.0, 1.0)
    else:
        alpha_f = (cleaned > 127).astype(np.float32)

    out_bgr = np.zeros((cleaned.shape[0], cleaned.shape[1], 3), dtype=np.uint8)
    green_bgr = np.array([green_rgb[2], green_rgb[1], green_rgb[0]], dtype=np.float32)
    out_bgr[:, :, :] = np.rint(alpha_f[:, :, None] * green_bgr[None, None, :]).astype(np.uint8)
    return out_bgr
