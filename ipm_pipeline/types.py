"""Pure core data structures shared across IO, geometry, IPM, and LiDAR modules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .geometry import Transform3D, camera_link_to_optical_rot, rot_x, rot_y, rot_z


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class CameraExtrinsics:
    """Camera pose relative to vehicle base_link and ground plane."""

    t_base_cam: np.ndarray
    r_base_opt: np.ndarray
    height_above_ground: float
    gps_to_cam_fwd: float
    gps_to_cam_left: float
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_base_cam", np.asarray(self.t_base_cam, dtype=np.float64).reshape(3))
        object.__setattr__(self, "r_base_opt", np.asarray(self.r_base_opt, dtype=np.float64).reshape(3, 3))

    @classmethod
    def from_transforms(
        cls,
        T_base_cam: Transform3D,
        T_base_gps: Transform3D,
        height_above_ground: float,
        frame_convention: str = "ros",
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> CameraExtrinsics:
        r_base_opt = T_base_cam.R @ camera_link_to_optical_rot(frame_convention)
        lever = T_base_cam.t - T_base_gps.t
        return cls(
            t_base_cam=T_base_cam.t,
            r_base_opt=r_base_opt,
            height_above_ground=float(height_above_ground),
            gps_to_cam_fwd=float(lever[0]),
            gps_to_cam_left=float(lever[1]),
            pitch_deg=float(pitch_deg),
            yaw_deg=float(yaw_deg),
            roll_deg=float(roll_deg),
        )

    def effective_r_base_opt(self) -> np.ndarray:
        """Camera-optical-to-base rotation including optional fine-tuning RPY offsets."""
        if self.pitch_deg == 0.0 and self.yaw_deg == 0.0 and self.roll_deg == 0.0:
            return self.r_base_opt
        r_extra = (
            rot_y(math.radians(self.pitch_deg))
            @ rot_x(math.radians(self.roll_deg))
            @ rot_z(math.radians(self.yaw_deg))
        )
        return r_extra @ self.r_base_opt

    def horizontal_yaw_in_base(self) -> float:
        """Horizontal heading (rad, +X fwd, +Y left) of the camera optical +Z axis in base_link."""
        fwd_base = self.effective_r_base_opt()[:, 2]
        return math.atan2(float(fwd_base[1]), float(fwd_base[0]))


@dataclass(frozen=True)
class CameraConfig:
    """Complete named camera configuration (intrinsics + extrinsics)."""

    name: str
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics

    @property
    def width(self) -> int:
        return self.intrinsics.width

    @property
    def height(self) -> int:
        return self.intrinsics.height

    @property
    def fx(self) -> float:
        return self.intrinsics.fx

    @property
    def fy(self) -> float:
        return self.intrinsics.fy

    @property
    def cx(self) -> float:
        return self.intrinsics.cx

    @property
    def cy(self) -> float:
        return self.intrinsics.cy

    @property
    def height_above_ground(self) -> float:
        return self.extrinsics.height_above_ground

    @property
    def gps_to_cam_fwd(self) -> float:
        return self.extrinsics.gps_to_cam_fwd

    @property
    def gps_to_cam_left(self) -> float:
        return self.extrinsics.gps_to_cam_left

    @property
    def pitch_deg(self) -> float:
        return self.extrinsics.pitch_deg

    @property
    def yaw_deg(self) -> float:
        return self.extrinsics.yaw_deg

    @property
    def roll_deg(self) -> float:
        return self.extrinsics.roll_deg


@dataclass(frozen=True)
class SensorRig:
    """Resolved rigid transforms for the rover sensor suite relative to base_link."""

    base_link: str
    T_base_gps: Transform3D
    T_base_lidar: Transform3D
    T_base_imu: Transform3D = field(default_factory=Transform3D.identity)
    camera_transforms: dict[str, Transform3D] = field(default_factory=dict)
    camera_heights: dict[str, float] = field(default_factory=dict)
    camera_links: dict[str, str] = field(default_factory=dict)
    ground_link: str | None = None
    has_lidar: bool = False

    @property
    def gps_in_base(self) -> np.ndarray:
        return self.T_base_gps.t


@dataclass(frozen=True)
class GPSData:
    """Raw timestamped WGS84 GPS samples."""

    timestamps_s: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    altitude: np.ndarray


@dataclass(frozen=True)
class IMUData:
    """Raw timestamped IMU samples."""

    timestamps_s: np.ndarray
    angular_vel: np.ndarray  # Nx3 (gx, gy, gz) in IMU frame
    orientation_xyzw: np.ndarray  # Nx4 (qx, qy, qz, qw)
    linear_accel: np.ndarray | None = None  # Nx3 (ax, ay, az) in IMU frame (m/s^2)
    has_orientation: bool = True


@dataclass(frozen=True)
class GeoGridSpec:
    """2D georeferenced ENU raster geometry."""

    east_min_m: float
    north_max_m: float
    resolution_m_per_px: float
    height_px: int
    width_px: int

    @property
    def east_max_m(self) -> float:
        return self.east_min_m + self.width_px * self.resolution_m_per_px

    @property
    def north_min_m(self) -> float:
        return self.north_max_m - self.height_px * self.resolution_m_per_px


class TrajectoryProvider(Protocol):
    """Protocol for querying vehicle ENU pose at an arbitrary Unix timestamp."""

    t_gps: np.ndarray
    t_imu: np.ndarray
    east: np.ndarray
    north: np.ndarray
    ref_lla: tuple[float, float, float]
    gyro_bias_rad_s: float
    heading_rmse_deg: float

    def pose_at(self, t: float) -> tuple[float, float, float, float, float]:
        """Return (east_m, north_m, yaw_rad, dyn_roll_rad, dyn_pitch_rad)."""
        ...
