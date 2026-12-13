"""Dataset I/O loaders and writers (GPS/IMU CSV, masks, images, metadata JSON)."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..types import GPSData, IMUData

IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png")


def parse_timestamp_s(path: Path) -> float:
    """Parse Unix epoch seconds from `<idx>_<ns>`, `<ns>`, or `YYYYMMDD_HHMMSS_us` stems."""
    stem = path.stem
    parts = stem.split("_")
    if parts[-1].isdigit() and len(parts[-1]) >= 15:
        return int(parts[-1]) * 1e-9
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S_%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError as exc:
        raise ValueError(f"Unrecognized timestamp format in filename: {path.name}") from exc


def find_sensor_csv(sensor_dir: Path, candidates: tuple[str, ...]) -> Path:
    """Resolve the first existing CSV file among candidate names inside sensor_dir."""
    for name in candidates:
        p = sensor_dir / name
        if p.is_file():
            return p
    tried = ", ".join(str(sensor_dir / n) for n in candidates)
    raise FileNotFoundError(f"Could not find sensor CSV (tried: {tried})")


def _resolve_timestamp_indices(header: list[str]) -> tuple[str, tuple[int, ...]]:
    col = {name.strip(): idx for idx, name in enumerate(header)}
    if "timestamp_ns" in col:
        return "ns", (col["timestamp_ns"],)
    if "sec" in col and "nanosec" in col:
        return "sec_ns", (col["sec"], col["nanosec"])
    if "timestamp" in col:
        return "ts", (col["timestamp"],)
    raise KeyError(f"CSV missing timestamp column ('timestamp_ns', 'sec'+'nanosec', or 'timestamp'): {header}")


def _parse_row_timestamp_s(row: list[str], ts_mode: str, ts_idx: tuple[int, ...]) -> float:
    if ts_mode == "ns":
        return int(row[ts_idx[0]]) * 1e-9
    if ts_mode == "sec_ns":
        return int(row[ts_idx[0]]) + int(row[ts_idx[1]]) * 1e-9
    val = float(row[ts_idx[0]])
    return val * 1e-9 if val > 1e14 else val


def load_gps_csv(gps_path: Path) -> GPSData:
    """Load ROS/plain GPS CSV (data.csv or gps.csv) into a GPSData container."""
    if not gps_path.is_file():
        raise FileNotFoundError(f"GPS CSV not found: {gps_path}")

    ts, lats, lons, alts = [], [], [], []
    with gps_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise RuntimeError(f"GPS CSV is empty: {gps_path}")
        col = {name.strip(): idx for idx, name in enumerate(header)}
        ts_mode, ts_idx = _resolve_timestamp_indices(header)

        i_lat = col["latitude"]
        i_lon = col["longitude"]
        i_alt = col.get("altitude")
        i_status = col.get("status")

        for row in reader:
            if not row:
                continue
            if i_status is not None and int(float(row[i_status])) < 0:
                continue
            lat = float(row[i_lat])
            lon = float(row[i_lon])
            alt = float(row[i_alt]) if i_alt is not None else 0.0
            if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt)):
                continue
            ts.append(_parse_row_timestamp_s(row, ts_mode, ts_idx))
            lats.append(lat)
            lons.append(lon)
            alts.append(alt)

    if not ts:
        raise RuntimeError(f"No valid GPS fixes found in {gps_path}")
    return GPSData(
        timestamps_s=np.asarray(ts, dtype=np.float64),
        latitude=np.asarray(lats, dtype=np.float64),
        longitude=np.asarray(lons, dtype=np.float64),
        altitude=np.asarray(alts, dtype=np.float64),
    )


def load_imu_csv(imu_path: Path) -> IMUData:
    """Load ROS/plain IMU CSV (data.csv or imu.csv) into an IMUData container."""
    if not imu_path.is_file():
        raise FileNotFoundError(f"IMU CSV not found: {imu_path}")

    ts, gx, gy, gz = [], [], [], []
    qx, qy, qz, qw = [], [], [], []
    ax, ay, az = [], [], []
    has_cov_invalid = False

    with imu_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise RuntimeError(f"IMU CSV is empty: {imu_path}")
        col = {name.strip(): idx for idx, name in enumerate(header)}
        ts_mode, ts_idx = _resolve_timestamp_indices(header)

        igx = col.get("angular_velocity_x", col.get("angular_x"))
        igy = col.get("angular_velocity_y", col.get("angular_y"))
        igz = col.get("angular_velocity_z", col.get("angular_z"))
        if igz is None:
            raise KeyError(f"IMU CSV missing angular velocity Z column: {header}")

        iqx = col.get("orientation_x")
        iqy = col.get("orientation_y")
        iqz = col.get("orientation_z")
        iqw = col.get("orientation_w")
        i_ocov = col.get("orientation_covariance")

        iax = col.get("linear_acceleration_x")
        iay = col.get("linear_acceleration_y")
        iaz = col.get("linear_acceleration_z")
        has_accel = iax is not None and iay is not None and iaz is not None

        for idx, row in enumerate(reader):
            if not row:
                continue
            if idx == 0 and i_ocov is not None:
                cov_str = row[i_ocov].strip()
                if cov_str.startswith("[-1"):
                    has_cov_invalid = True

            ts.append(_parse_row_timestamp_s(row, ts_mode, ts_idx))
            gx.append(float(row[igx]) if igx is not None else 0.0)
            gy.append(float(row[igy]) if igy is not None else 0.0)
            gz.append(float(row[igz]))

            if iqx is not None and iqy is not None and iqz is not None and iqw is not None:
                qx.append(float(row[iqx]))
                qy.append(float(row[iqy]))
                qz.append(float(row[iqz]))
                qw.append(float(row[iqw]))
            else:
                qx.append(0.0)
                qy.append(0.0)
                qz.append(0.0)
                qw.append(1.0)

            if has_accel:
                ax.append(float(row[iax]))  # type: ignore[arg-type]
                ay.append(float(row[iay]))  # type: ignore[arg-type]
                az.append(float(row[iaz]))  # type: ignore[arg-type]

    if not ts:
        raise RuntimeError(f"IMU CSV is empty: {imu_path}")

    quat = np.column_stack((qx, qy, qz, qw)).astype(np.float64)
    all_identity_quat = bool(
        np.all(quat[:, 0] == 0.0)
        and np.all(quat[:, 1] == 0.0)
        and np.all(quat[:, 2] == 0.0)
    )
    has_orientation = (
        not has_cov_invalid
        and not all_identity_quat
        and iqx is not None
    )
    linear_accel = np.column_stack((ax, ay, az)).astype(np.float64) if has_accel else None

    return IMUData(
        timestamps_s=np.asarray(ts, dtype=np.float64),
        angular_vel=np.column_stack((gx, gy, gz)).astype(np.float64),
        orientation_xyzw=quat,
        linear_accel=linear_accel,
        has_orientation=has_orientation,
    )


def list_mask_files(mask_dir: Path, max_frames: int | None = None) -> list[Path]:
    """List sorted image mask files in a directory."""
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    masks: list[Path] = []
    for ext in IMAGE_EXTENSIONS:
        masks.extend(mask_dir.glob(ext))
    masks = sorted(masks)
    if max_frames is not None:
        masks = masks[:max_frames]
    if not masks:
        raise FileNotFoundError(f"No mask images found in {mask_dir}")
    return masks


def infer_image_dimensions(mask_dir: Path, fallback: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    """Inspect the first readable mask in mask_dir to infer (width, height)."""
    if not mask_dir.is_dir():
        return fallback
    for ext in IMAGE_EXTENSIONS:
        for path in sorted(mask_dir.glob(ext)):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return int(img.shape[1]), int(img.shape[0])
    return fallback


def read_grayscale_mask(path: Path, target_width: int, target_height: int) -> np.ndarray | None:
    """Read a mask image as grayscale and resize to (target_width, target_height) if needed."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != (target_height, target_width):
        mask = cv2.resize(mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    return mask


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image with parent directory creation and error checking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to write image: {path}")


def write_json(path: Path, payload: dict) -> None:
    """Write formatted JSON metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
