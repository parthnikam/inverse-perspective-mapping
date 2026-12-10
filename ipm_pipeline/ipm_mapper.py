"""Timestamped Inverse Perspective Mapping (IPM) road mask accumulation and styling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import CameraConfig, rot_x, rot_y, rot_z
from .fusion import FusedTrajectory, parse_timestamp_s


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local BEV sample coordinates and image (u, v) mapping via ray-ground IPM."""
    n_fwd = int(round((fwd_max - fwd_min) / res))
    n_lat = int(round((2.0 * lat_half) / res))
    f_vals = np.linspace(fwd_min + 0.5 * res, fwd_max - 0.5 * res, n_fwd, dtype=np.float64)
    l_vals = np.linspace(-lat_half + 0.5 * res, lat_half - 0.5 * res, n_lat, dtype=np.float64)
    f_grid, l_grid = np.meshgrid(f_vals, l_vals, indexing="ij")

    cy_w, sy_w = math.cos(yaw), math.sin(yaw)
    world_e = cam_e + cy_w * f_grid - sy_w * l_grid
    world_n = cam_n + sy_w * f_grid + cy_w * l_grid

    r_wc = (
        rot_z(yaw)
        @ rot_y(pitch + math.radians(cfg.pitch_deg))
        @ rot_x(roll + math.radians(cfg.roll_deg))
        @ rot_z(math.radians(cfg.yaw_deg))
    )
    dx_w = world_e - cam_e
    dy_w = world_n - cam_n
    dz_w = np.full_like(dx_w, -cfg.height_above_ground)

    r_cw = r_wc.T
    x_cl = r_cw[0, 0] * dx_w + r_cw[0, 1] * dy_w + r_cw[0, 2] * dz_w
    y_cl = r_cw[1, 0] * dx_w + r_cw[1, 1] * dy_w + r_cw[1, 2] * dz_w
    z_cl = r_cw[2, 0] * dx_w + r_cw[2, 1] * dy_w + r_cw[2, 2] * dz_w

    # camera_link -> camera_optical_frame: X_opt = -Y_cl, Y_opt = -Z_cl, Z_opt = +X_cl
    z_opt = x_cl
    x_opt = -y_cl
    y_opt = -z_cl

    valid = z_opt > 0.5
    z_safe = np.where(valid, z_opt, 1.0)
    u = cfg.fx * (x_opt / z_safe) + cfg.cx
    v = cfg.fy * (y_opt / z_safe) + cfg.cy

    min_v = cfg.cy + 12.0
    valid &= (u >= 0.0) & (u <= cfg.width - 1.0) & (v >= min_v) & (v <= cfg.height - 1.0)
    weights = 1.0 / (1.0 + (f_grid / 5.5) ** 3)
    return u.astype(np.float32), v.astype(np.float32), world_e, world_n, weights.astype(np.float32), valid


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

    if edge_sigma_px > 0:
        alpha = cv2.GaussianBlur(cleaned, (0, 0), edge_sigma_px, borderType=cv2.BORDER_REPLICATE)
        alpha_f = np.clip((alpha.astype(np.float32) - 95.0) / (165.0 - 95.0), 0.0, 1.0)
    else:
        alpha_f = (cleaned > 127).astype(np.float32)

    out_bgr = np.zeros((cleaned.shape[0], cleaned.shape[1], 3), dtype=np.uint8)
    green_bgr = np.array([green_rgb[2], green_rgb[1], green_rgb[0]], dtype=np.float32)
    out_bgr[:, :, :] = np.rint(alpha_f[:, :, None] * green_bgr[None, None, :]).astype(np.uint8)
    return out_bgr


def build_ipm_road_map(
    data_root: Path,
    traj: FusedTrajectory,
    cfg: CameraConfig,
    output_dir: Path | None = None,
    output_name: str = "ipm_road_map_green.png",
    meta_name: str = "ipm_road_map_metadata.json",
    resolution: float = 0.05,
    fwd_min: float = 1.8,
    fwd_max: float = 13.5,
    lat: float = 11.0,
    prob_threshold: float = 0.40,
    min_mask_frac: float = 0.12,
    close_m: float = 2.0,
    use_dyn_attitude: bool = True,
    max_frames: int | None = None,
    debug_dir: Path | None = None,
) -> tuple[Path, Path, dict]:
    """Project all timestamped masks via IPM and save the green-on-black map and metadata."""
    out_dir = output_dir or data_root
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = data_root / "camera_mask"
    masks = sorted(
        list(mask_dir.glob("*.jpg")) + list(mask_dir.glob("*.jpeg")) + list(mask_dir.glob("*.png"))
    )
    if max_frames is not None:
        masks = masks[:max_frames]
    if not masks:
        raise FileNotFoundError(f"No masks found in {mask_dir}")

    margin = fwd_max + 5.0
    e_min = float(traj.east.min() - margin)
    e_max = float(traj.east.max() + margin)
    n_min = float(traj.north.min() - margin)
    n_max = float(traj.north.max() + margin)

    n_cols = int(math.ceil((e_max - e_min) / resolution))
    n_rows = int(math.ceil((n_max - n_min) / resolution))
    hits = np.zeros((n_rows, n_cols), dtype=np.float32)
    seen = np.zeros((n_rows, n_cols), dtype=np.float32)

    t_start = max(traj.t_gps[0], traj.t_imu[0])
    t_end = min(traj.t_gps[-1], traj.t_imu[-1])
    used = skipped_empty = 0
    cam_track_rc: list[tuple[int, int]] = []

    for idx, mpath in enumerate(masks):
        t = parse_timestamp_s(mpath)
        if t < t_start or t > t_end:
            continue
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != (cfg.height, cfg.width):
            mask = cv2.resize(mask, (cfg.width, cfg.height), interpolation=cv2.INTER_NEAREST)
        if float((mask >= 127).mean()) < min_mask_frac:
            skipped_empty += 1
            continue

        gps_e, gps_n, yaw, dyn_roll, dyn_pitch = traj.pose_at(t)
        if not use_dyn_attitude:
            dyn_roll, dyn_pitch = 0.0, 0.0

        cy_w, sy_w = math.cos(yaw), math.sin(yaw)
        cam_e = gps_e + cy_w * cfg.gps_to_cam_fwd - sy_w * cfg.gps_to_cam_left
        cam_n = gps_n + sy_w * cfg.gps_to_cam_fwd + cy_w * cfg.gps_to_cam_left

        u, v, we, wn, weights, valid = project_frame_ipm(
            cam_e, cam_n, yaw, dyn_roll, dyn_pitch, cfg, resolution, fwd_min, fwd_max, lat
        )
        sampled = cv2.remap(mask, u, v, cv2.INTER_NEAREST, borderValue=0) >= 127

        cols = np.rint((we - e_min) / resolution).astype(np.int64)
        rows = np.rint((n_max - wn) / resolution).astype(np.int64)
        inside = valid & (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)

        flat_idx = (rows[inside] * n_cols + cols[inside]).astype(np.int64)
        w_inside = weights[inside]
        np.add.at(seen.reshape(-1), flat_idx, w_inside)
        np.add.at(hits.reshape(-1), flat_idx, sampled[inside].astype(np.float32) * w_inside)

        cam_track_rc.append((int(round((n_max - cam_n) / resolution)), int(round((cam_e - e_min) / resolution))))
        used += 1
        if (idx + 1) % 300 == 0:
            print(f"[IPM] Processed {idx + 1}/{len(masks)} masks...")

    if used == 0:
        raise RuntimeError("No masks overlapped GPS/IMU time coverage.")

    prob = np.divide(hits, seen, out=np.zeros_like(hits), where=seen > 0.0)
    nz_r, nz_c = np.nonzero(seen > 0.0)
    pad = 20
    r0, r1 = max(0, int(nz_r.min()) - pad), min(n_rows, int(nz_r.max()) + pad + 1)
    c0, c1 = max(0, int(nz_c.min()) - pad), min(n_cols, int(nz_c.max()) + pad + 1)

    prob_crop = prob[r0:r1, c0:c1]
    seen_crop = seen[r0:r1, c0:c1]
    pad_out = 80
    green_map = stylize_green_black(
        prob_crop, seen_crop, prob_threshold=prob_threshold, close_m=close_m, padding_px=pad_out, resolution_m=resolution
    )

    out_path = out_dir / output_name
    if not cv2.imwrite(str(out_path), green_map):
        raise RuntimeError(f"Failed to write {out_path}")

    meta = {
        "output_image": str(out_path),
        "width_px": int(green_map.shape[1]),
        "height_px": int(green_map.shape[0]),
        "resolution_m_per_px": resolution,
        "frames_used": used,
        "frames_total": len(masks),
        "frames_skipped_empty": skipped_empty,
        "origin_lla": list(traj.ref_lla),
        "east_min_m": float(e_min + (c0 - pad_out) * resolution),
        "north_max_m": float(n_max - (r0 - pad_out) * resolution),
        "camera_intrinsics": {"fx": cfg.fx, "fy": cfg.fy, "cx": cfg.cx, "cy": cfg.cy},
        "camera_extrinsics": {
            "height_above_ground_m": cfg.height_above_ground,
            "pitch_deg": cfg.pitch_deg,
            "yaw_deg": cfg.yaw_deg,
            "gps_to_cam_fwd_m": cfg.gps_to_cam_fwd,
        },
        "gyro_bias_deg_per_s": round(math.degrees(traj.gyro_bias_rad_s), 5),
        "heading_course_rmse_deg": round(traj.heading_rmse_deg, 3),
    }
    meta_path = out_dir / meta_name
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "ipm_prob.png"), np.clip(prob_crop * 255.0, 0, 255).astype(np.uint8))
        overlay = green_map.copy()
        pts = np.array([[c - c0 + pad_out, r - r0 + pad_out] for r, c in cam_track_rc], dtype=np.int32)
        if len(pts) > 1:
            cv2.polylines(overlay, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(overlay, tuple(pts[0]), 7, (255, 160, 0), -1)
            cv2.circle(overlay, tuple(pts[-1]), 7, (0, 80, 255), -1)
        cv2.imwrite(str(debug_dir / "ipm_green_with_track.png"), overlay)

    print(f"[IPM] Done: {used}/{len(masks)} frames (skipped {skipped_empty}) -> {out_path} ({green_map.shape[1]}x{green_map.shape[0]})")
    return out_path, meta_path, meta
