"""GPS (WGS84 -> ENU) and 100 Hz IMU sensor fusion for timestamped vehicle poses."""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# WGS84 ellipsoid constants for precise local ENU conversion
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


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


def _read_timestamp_s(row: dict[str, str]) -> float:
    if "timestamp_ns" in row:
        return int(row["timestamp_ns"]) * 1e-9
    if "timestamp" in row:
        val = float(row["timestamp"])
        return val * 1e-9 if val > 1e14 else val
    raise KeyError("CSV missing 'timestamp_ns' or 'timestamp' column")


def load_gps_enu(gps_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Read gps.csv and convert lat/lon/alt to local ENU meters relative to the first sample."""
    ts, lats, lons, alts = [], [], [], []
    with gps_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ts.append(_read_timestamp_s(row))
            lats.append(float(row["latitude"]))
            lons.append(float(row["longitude"]))
            alts.append(float(row.get("altitude", 0.0)))

    t = np.asarray(ts, dtype=np.float64)
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    alt = np.asarray(alts, dtype=np.float64)

    order = np.argsort(t)
    t, lat, lon, alt = t[order], lat[order], lon[order], alt[order]

    lat0, lon0, alt0 = float(lat[0]), float(lon[0]), float(alt[0])
    lat0_rad = math.radians(lat0)
    sin_lat = math.sin(lat0_rad)
    cos_lat = math.cos(lat0_rad)
    denom = math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    r_n = _WGS84_A / denom
    r_m = _WGS84_A * (1.0 - _WGS84_E2) / (denom ** 3)

    east = np.radians(lon - lon0) * r_n * cos_lat
    north = np.radians(lat - lat0) * r_m
    return t, east, north, (lat0, lon0, alt0)


def _quat_to_roll_pitch_yaw(
    qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def _gaussian_smooth_1d(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0.0 or len(values) < 3:
        return values.copy()
    radius = max(1, int(math.ceil(3.0 * sigma_samples)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


class FusedTrajectory:
    """Fuses 5 Hz ENU GPS positions with 100 Hz IMU gyro/attitude for timestamped pose queries."""

    def __init__(self, gps_path: Path, imu_path: Path, min_course_speed: float = 0.65):
        t_gps, east, north, ref_lla = load_gps_enu(gps_path)
        self.t_gps = t_gps
        self.ref_lla = ref_lla
        self.east = _gaussian_smooth_1d(east, 1.2)
        self.north = _gaussian_smooth_1d(north, 1.2)

        t_imu, gz, qx, qy, qz, qw = [], [], [], [], [], []
        with imu_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t_imu.append(_read_timestamp_s(row))
                gz.append(float(row["angular_z"]))
                qx.append(float(row["orientation_x"]))
                qy.append(float(row["orientation_y"]))
                qz.append(float(row["orientation_z"]))
                qw.append(float(row["orientation_w"]))

        self.t_imu = np.asarray(t_imu, dtype=np.float64)
        order = np.argsort(self.t_imu)
        self.t_imu = self.t_imu[order]
        gz_arr = np.asarray(gz, dtype=np.float64)[order]
        qx_arr = np.asarray(qx, dtype=np.float64)[order]
        qy_arr = np.asarray(qy, dtype=np.float64)[order]
        qz_arr = np.asarray(qz, dtype=np.float64)[order]
        qw_arr = np.asarray(qw, dtype=np.float64)[order]

        roll_raw, pitch_raw, _ = _quat_to_roll_pitch_yaw(qx_arr, qy_arr, qz_arr, qw_arr)
        self.dyn_roll = np.clip(roll_raw - float(np.median(roll_raw)), -math.radians(5.0), math.radians(5.0))
        self.dyn_pitch = np.clip(pitch_raw - float(np.median(pitch_raw)), -math.radians(5.0), math.radians(5.0))

        dt_imu = np.diff(self.t_imu)
        gyro_int = np.r_[0.0, np.cumsum(0.5 * (gz_arr[1:] + gz_arr[:-1]) * dt_imu)]

        de = np.diff(east)
        dn = np.diff(north)
        dt_g = np.maximum(np.diff(t_gps), 1e-6)
        spd = np.hypot(de, dn) / dt_g
        moving = spd >= min_course_speed
        if int(moving.sum()) < 5:
            raise RuntimeError("Insufficient moving GPS samples to calibrate heading.")

        t_mid = 0.5 * (t_gps[:-1] + t_gps[1:])
        gps_course = np.arctan2(dn[moving], de[moving])
        t_move = t_mid[moving]
        gyro_move = np.interp(t_move, self.t_imu, gyro_int)

        diff_wrapped = np.arctan2(np.sin(gps_course - gyro_move), np.cos(gps_course - gyro_move))
        diff_unwrapped = np.unwrap(diff_wrapped)
        t_rel = t_move - self.t_imu[0]

        slope, intercept = np.polyfit(t_rel, diff_unwrapped, 1)
        resid = diff_unwrapped - (slope * t_rel + intercept)
        mad = max(float(np.median(np.abs(resid - np.median(resid)))), 1e-4)
        inliers = np.abs(resid - np.median(resid)) <= 3.0 * 1.4826 * mad
        if int(inliers.sum()) >= 5:
            slope, intercept = np.polyfit(t_rel[inliers], diff_unwrapped[inliers], 1)

        self.gyro_bias_rad_s = float(-slope)
        yaw_gyro = gyro_int + slope * (self.t_imu - self.t_imu[0]) + intercept

        corr_pts = _gaussian_smooth_1d(diff_unwrapped - (slope * t_rel + intercept), 15.0)
        self.yaw_imu = yaw_gyro + np.interp(self.t_imu, t_move, corr_pts)

        yaw_at_move = np.interp(t_move, self.t_imu, self.yaw_imu)
        yaw_err = np.arctan2(np.sin(gps_course - yaw_at_move), np.cos(gps_course - yaw_at_move))
        self.heading_rmse_deg = float(np.sqrt(np.mean(np.degrees(yaw_err) ** 2)))

    def pose_at(self, t: float) -> tuple[float, float, float, float, float]:
        """Return (east_m, north_m, yaw_rad, dyn_roll_rad, dyn_pitch_rad) at timestamp t."""
        e = float(np.interp(t, self.t_gps, self.east))
        n = float(np.interp(t, self.t_gps, self.north))
        yaw = float(np.interp(t, self.t_imu, self.yaw_imu))
        roll = float(np.interp(t, self.t_imu, self.dyn_roll))
        pitch = float(np.interp(t, self.t_imu, self.dyn_pitch))
        return e, n, yaw, roll, pitch
