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


def complementary_tilt_filter(
    t_imu: np.ndarray,
    gx_base: np.ndarray,
    gy_base: np.ndarray,
    accel_base_corr: np.ndarray,
    tau_s: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse non-uniform-rate 3-axis gyro and accelerometer specific force into (roll, pitch) rad.

    Uses exact exponential decay `alpha = exp(-dt / tau)` so bursty/non-uniform IMU
    timestamps retain a consistent cutoff frequency.
    """
    ax = accel_base_corr[:, 0]
    ay = accel_base_corr[:, 1]
    az = accel_base_corr[:, 2]

    # ROS body (+X fwd, +Y left, +Z up):
    # gravity reaction at (roll phi, pitch theta) is [-g sin(theta), g cos(theta) sin(phi), g cos(theta) cos(phi)].
    roll_acc = np.arctan2(ay, az)
    pitch_acc = np.arctan2(-ax, np.hypot(ay, az))

    if len(t_imu) < 2:
        return roll_acc, pitch_acc

    dt = np.maximum(np.diff(t_imu), 0.0)
    alpha = np.exp(-dt / max(tau_s, 1e-3))
    one_m_a = 1.0 - alpha

    gx_mid = 0.5 * (gx_base[1:] + gx_base[:-1]) * dt
    gy_mid = 0.5 * (gy_base[1:] + gy_base[:-1]) * dt

    init_n = min(200, len(roll_acc))
    r_cur = float(np.median(roll_acc[:init_n]))
    p_cur = float(np.median(pitch_acc[:init_n]))
    r_out = [r_cur]
    p_out = [p_cur]

    for ak, bk, dx, dy, rk, pk in zip(
        alpha.tolist(),
        one_m_a.tolist(),
        gx_mid.tolist(),
        gy_mid.tolist(),
        roll_acc[1:].tolist(),
        pitch_acc[1:].tolist(),
    ):
        r_cur = ak * (r_cur + dx) + bk * rk
        p_cur = ak * (p_cur + dy) + bk * pk
        r_out.append(r_cur)
        p_out.append(p_cur)

    return np.asarray(r_out, dtype=np.float64), np.asarray(p_out, dtype=np.float64)


class FusedTrajectory:
    """Fuses ENU GPS positions with high-rate IMU gyro/accel/attitude for timestamped pose queries."""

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
            ang_base = ang_vel @ r_bi.T
        else:
            r_bi = None
            ang_base = ang_vel

        gx_base, gy_base, gz_arr = ang_base[:, 0], ang_base[:, 1], ang_base[:, 2]

        dt_imu = np.maximum(np.diff(self.t_imu), 0.0)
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

        if imu_data.has_orientation:
            roll_raw, pitch_raw = imu_quat_to_base_roll_pitch(quat, r_base_imu=r_bi)
        elif imu_data.linear_accel is not None:
            accel_arr = np.asarray(imu_data.linear_accel, dtype=np.float64)[order]
            accel_base = (accel_arr @ r_bi.T) if r_bi is not None else accel_arr.copy()

            # Compensate longitudinal (dv/dt) and centripetal (v * yaw_rate) accelerations
            # Use raw ENU differences so edge position-padding does not induce artificial boundary accel.
            spd_smooth = gaussian_smooth_1d(spd, 2.0)
            v_imu = np.interp(self.t_imu, t_mid, spd_smooth)
            a_long_gps = np.gradient(spd_smooth, t_mid) if len(t_mid) >= 2 else np.zeros_like(t_mid)
            a_long_imu = np.interp(self.t_imu, t_mid, a_long_gps) if len(t_mid) >= 2 else np.zeros_like(self.t_imu)
            gz_unbiased = gz_arr - self.gyro_bias_rad_s

            accel_corr = accel_base.copy()
            accel_corr[:, 0] -= a_long_imu
            accel_corr[:, 1] -= v_imu * gz_unbiased

            roll_raw, pitch_raw = complementary_tilt_filter(
                self.t_imu, gx_base, gy_base, accel_corr, tau_s=1.5
            )
        else:
            roll_raw = np.zeros_like(self.t_imu)
            pitch_raw = np.zeros_like(self.t_imu)

        self.dyn_roll = np.clip(roll_raw - float(np.median(roll_raw)), -math.radians(5.0), math.radians(5.0))
        self.dyn_pitch = np.clip(pitch_raw - float(np.median(pitch_raw)), -math.radians(5.0), math.radians(5.0))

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
