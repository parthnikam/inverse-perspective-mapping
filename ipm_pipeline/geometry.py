"""Pure 3D rotation, rigid-body transform, and camera-frame convention utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Maps vectors from ROS optical frame (+X right, +Y down, +Z forward)
# into ROS camera_link frame (+X forward, +Y left, +Z up):
#   v_cl = [z_opt, -x_opt, -y_opt] = R_ROS_TO_OPT @ v_opt
R_ROS_TO_OPT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Converts URDF camera link with (+X fwd, +Y right, +Z down) to ROS (+X fwd, +Y left, +Z up).
R_X_FWD_Y_RIGHT_Z_DOWN_TO_ROS = np.diag([1.0, -1.0, -1.0])

VALID_CAM_CONVENTIONS = ("ros", "optical", "x_fwd_y_right_z_down")


def rot_x(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix around the X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix around the Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix around the Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF/ROS fixed-axis RPY (extrinsic XYZ = intrinsic ZYX) to 3x3 rotation matrix."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 1e-12 else 0.0
    x, y, z, w = qx, qy, qz, qw
    return np.array(
        [
            [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_array_to_rpy(
    qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized conversion of (x, y, z, w) quaternions to (roll, pitch, yaw) in radians."""
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def imu_quat_to_base_roll_pitch(
    quat_xyzw: np.ndarray,
    r_base_imu: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract vehicle roll and pitch from IMU quaternions, accounting for IMU->base rotation."""
    qx, qy, qz, qw = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    if r_base_imu is None or np.allclose(r_base_imu, np.eye(3), atol=1e-6):
        roll, pitch, _ = quat_array_to_rpy(qx, qy, qz, qw)
        return roll, pitch

    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = np.where(n > 1e-12, 2.0 / np.maximum(n, 1e-12), 0.0)
    r_wi = np.empty((len(qx), 3, 3), dtype=np.float64)
    r_wi[:, 0, 0] = 1.0 - s * (qy * qy + qz * qz)
    r_wi[:, 0, 1] = s * (qx * qy - qz * qw)
    r_wi[:, 0, 2] = s * (qx * qz + qy * qw)
    r_wi[:, 1, 0] = s * (qx * qy + qz * qw)
    r_wi[:, 1, 1] = 1.0 - s * (qx * qx + qz * qz)
    r_wi[:, 1, 2] = s * (qy * qz - qx * qw)
    r_wi[:, 2, 0] = s * (qx * qz - qy * qw)
    r_wi[:, 2, 1] = s * (qy * qz + qx * qw)
    r_wi[:, 2, 2] = 1.0 - s * (qx * qx + qy * qy)

    r_wb = r_wi @ np.asarray(r_base_imu, dtype=np.float64).reshape(3, 3).T
    roll = np.arctan2(r_wb[:, 2, 1], r_wb[:, 2, 2])
    pitch = np.arcsin(np.clip(-r_wb[:, 2, 0], -1.0, 1.0))
    return roll, pitch


def camera_link_to_optical_rot(convention: str) -> np.ndarray:
    """Return 3x3 matrix mapping vectors in optical frame to the named camera link frame."""
    if convention == "ros":
        return R_ROS_TO_OPT.copy()
    if convention == "optical":
        return np.eye(3, dtype=np.float64)
    if convention == "x_fwd_y_right_z_down":
        return R_X_FWD_Y_RIGHT_Z_DOWN_TO_ROS @ R_ROS_TO_OPT
    raise ValueError(
        f"Unsupported camera frame convention '{convention}'. "
        f"Expected one of {VALID_CAM_CONVENTIONS}."
    )


@dataclass(frozen=True)
class Transform3D:
    """Rigid 3D transformation p_parent = R @ p_child + t."""

    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        r_arr = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        t_arr = np.asarray(self.t, dtype=np.float64).reshape(3)
        object.__setattr__(self, "R", r_arr)
        object.__setattr__(self, "t", t_arr)

    @classmethod
    def identity(cls) -> Transform3D:
        return cls(R=np.eye(3, dtype=np.float64), t=np.zeros(3, dtype=np.float64))

    @classmethod
    def from_xyz_rpy(
        cls, xyz: tuple[float, float, float] | np.ndarray, rpy: tuple[float, float, float] | np.ndarray
    ) -> Transform3D:
        return cls(R=rpy_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2])), t=np.asarray(xyz, dtype=np.float64))

    @classmethod
    def from_xyz_quat(
        cls,
        xyz: tuple[float, float, float] | np.ndarray,
        quat_xyzw: tuple[float, float, float, float] | np.ndarray,
    ) -> Transform3D:
        return cls(
            R=quat_to_rot(float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])),
            t=np.asarray(xyz, dtype=np.float64),
        )

    def compose(self, other: Transform3D) -> Transform3D:
        """Return T_ac = T_ab @ T_bc so p_a = T_ac.apply(p_c)."""
        return Transform3D(R=self.R @ other.R, t=self.R @ other.t + self.t)

    def __matmul__(self, other: Transform3D) -> Transform3D:
        return self.compose(other)

    def inverse(self) -> Transform3D:
        """Return the inverse rigid transform."""
        r_inv = self.R.T
        return Transform3D(R=r_inv, t=-(r_inv @ self.t))

    def apply(self, pts: np.ndarray) -> np.ndarray:
        """Transform a (3,) point or (N, 3) array of points."""
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 1:
            return self.R @ arr + self.t
        return (self.R @ arr.T).T + self.t
