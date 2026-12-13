"""Dataset I/O loaders and writers (GPS/IMU CSV, masks, images, metadata JSON)."""

from __future__ import annotations

import csv
import json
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


def _read_csv_timestamp_s(row: dict[str, str]) -> float:
    if "timestamp_ns" in row:
        return int(row["timestamp_ns"]) * 1e-9
    if "timestamp" in row:
        val = float(row["timestamp"])
        return val * 1e-9 if val > 1e14 else val
    raise KeyError("CSV missing 'timestamp_ns' or 'timestamp' column")


def load_gps_csv(gps_path: Path) -> GPSData:
    """Load gps.csv into a GPSData container."""
    if not gps_path.is_file():
        raise FileNotFoundError(f"GPS CSV not found: {gps_path}")
    ts, lats, lons, alts = [], [], [], []
    with gps_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ts.append(_read_csv_timestamp_s(row))
            lats.append(float(row["latitude"]))
            lons.append(float(row["longitude"]))
            alts.append(float(row.get("altitude", 0.0)))

    if not ts:
        raise RuntimeError(f"GPS CSV is empty: {gps_path}")
    return GPSData(
        timestamps_s=np.asarray(ts, dtype=np.float64),
        latitude=np.asarray(lats, dtype=np.float64),
        longitude=np.asarray(lons, dtype=np.float64),
        altitude=np.asarray(alts, dtype=np.float64),
    )


def load_imu_csv(imu_path: Path) -> IMUData:
    """Load imu.csv into an IMUData container."""
    if not imu_path.is_file():
        raise FileNotFoundError(f"IMU CSV not found: {imu_path}")
    ts, gx, gy, gz, qx, qy, qz, qw = [], [], [], [], [], [], [], []
    with imu_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ts.append(_read_csv_timestamp_s(row))
            gx.append(float(row.get("angular_x", 0.0)))
            gy.append(float(row.get("angular_y", 0.0)))
            gz.append(float(row["angular_z"]))
            qx.append(float(row["orientation_x"]))
            qy.append(float(row["orientation_y"]))
            qz.append(float(row["orientation_z"]))
            qw.append(float(row["orientation_w"]))

    if not ts:
        raise RuntimeError(f"IMU CSV is empty: {imu_path}")
    return IMUData(
        timestamps_s=np.asarray(ts, dtype=np.float64),
        angular_vel=np.column_stack((gx, gy, gz)).astype(np.float64),
        orientation_xyzw=np.column_stack((qx, qy, qz, qw)).astype(np.float64),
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
