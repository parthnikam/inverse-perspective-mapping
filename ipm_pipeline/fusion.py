"""Pure GPS (WGS84 -> ENU) and IMU sensor fusion mathematics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .geometry import imu_quat_to_base_roll_pitch
from .types import GPSData, IMUData

# WGS84 ellipsoid constants for precise local ENU conversion
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def wgs84_to_enu(
    timestamps_s: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    alt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Convert sorted/unsorted WGS84 (lat, lon, alt) arrays to local ENU meters relative to first fix."""
    t = np.asarray(timestamps_s, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    alt_arr = np.asarray(alt, dtype=np.float64)

    order = np.argsort(t)
    t, lat_arr, lon_arr, alt_arr = t[order], lat_arr[order], lon_arr[order], alt_arr[order]

    lat0, lon0, alt0 = float(lat_arr[0]), float(lon_arr[0]), float(alt_arr[0])
    lat0_rad = math.radians(lat0)
    sin_lat = math.sin(lat0_rad)
    cos_lat = math.cos(lat0_rad)
    denom = math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    r_n = _WGS84_A / denom
    r_m = _WGS84_A * (1.0 - _WGS84_E2) / (denom ** 3)

    east = np.radians(lon_arr - lon0) * r_n * cos_lat
    north = np.radians(lat_arr - lat0) * r_m
    return t, east, north, (lat0, lon0, alt0)


def gaussian_smooth_1d(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Apply edge-padded 1D Gaussian smoothing."""
    if sigma_samples <= 0.0 or len(values) < 3:
        return values.copy()
    radius = max(1, int(math.ceil(3.0 * sigma_samples)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


class FusedTrajectory:
    """Fuses ENU GPS positions with high-rate IMU gyro/attitude for timestamped pose queries."""

    def __init__(
        self,
        gps_path: Path | None = None,
        imu_path: Path | None = None,
        min_course_speed: float = 0.65,
        *,
        gps_data: GPSData | None = None,
        imu_data: IMUData | None = None,
        r_base_imu: np.ndarray | None = None,
    ):
        if gps_data is None or imu_data is None:
            if gps_path is None or imu_path is None:
                raise ValueError("Provide either (gps_data, imu_data) or (gps_path, imu_path).")
            from .io.datasets import load_gps_csv, load_imu_csv

            gps_data = load_gps_csv(gps_path)
            imu_data = load_imu_csv(imu_path)

        t_gps, east_raw, north_raw, ref_lla = wgs84_to_enu(
            gps_data.timestamps_s, gps_data.latitude, gps_data.longitude, gps_data.altitude
        )
        self.t_gps = t_gps
        self.ref_lla = ref_lla
        self.east = gaussian_smooth_1d(east_raw, 1.2)
        self.north = gaussian_smooth_1d(north_raw, 1.2)

        order = np.argsort(imu_data.timestamps_s)
        self.t_imu = np.asarray(imu_data.timestamps_s, dtype=np.float64)[order]
        ang_vel = np.asarray(imu_data.angular_vel, dtype=np.float64)[order]
        quat = np.asarray(imu_data.orientation_xyzw, dtype=np.float64)[order]

        if r_base_imu is not None:
            r_bi = np.asarray(r_base_imu, dtype=np.float64).reshape(3, 3)
            gz_arr = (ang_vel @ r_bi.T)[:, 2]
        else:
            r_bi = None
            gz_arr = ang_vel[:, 2]

        roll_raw, pitch_raw = imu_quat_to_base_roll_pitch(quat, r_base_imu=r_bi)
        self.dyn_roll = np.clip(roll_raw - float(np.median(roll_raw)), -math.radians(5.0), math.radians(5.0))
        self.dyn_pitch = np.clip(pitch_raw - float(np.median(pitch_raw)), -math.radians(5.0), math.radians(5.0))

        dt_imu = np.diff(self.t_imu)
        gyro_int = np.r_[0.0, np.cumsum(0.5 * (gz_arr[1:] + gz_arr[:-1]) * dt_imu)]

        de = np.diff(east_raw)
        dn = np.diff(north_raw)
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

        corr_pts = gaussian_smooth_1d(diff_unwrapped - (slope * t_rel + intercept), 15.0)
        self.yaw_imu = yaw_gyro + np.interp(self.t_imu, t_move, corr_pts)

        yaw_at_move = np.interp(t_move, self.t_imu, self.yaw_imu)
        yaw_err = np.arctan2(np.sin(gps_course - yaw_at_move), np.cos(gps_course - yaw_at_move))
        self.heading_rmse_deg = float(np.sqrt(np.mean(np.degrees(yaw_err) ** 2)))

    @classmethod
    def from_arrays(
        cls,
        gps_data: GPSData,
        imu_data: IMUData,
        min_course_speed: float = 0.65,
        r_base_imu: np.ndarray | None = None,
    ) -> FusedTrajectory:
        return cls(
            gps_data=gps_data,
            imu_data=imu_data,
            min_course_speed=min_course_speed,
            r_base_imu=r_base_imu,
        )

    def pose_at(self, t: float) -> tuple[float, float, float, float, float]:
        """Return (east_m, north_m, yaw_rad, dyn_roll_rad, dyn_pitch_rad) at timestamp t."""
        e = float(np.interp(t, self.t_gps, self.east))
        n = float(np.interp(t, self.t_gps, self.north))
        yaw = float(np.interp(t, self.t_imu, self.yaw_imu))
        roll = float(np.interp(t, self.t_imu, self.dyn_roll))
        pitch = float(np.interp(t, self.t_imu, self.dyn_pitch))
        return e, n, yaw, roll, pitch
