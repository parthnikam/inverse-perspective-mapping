"""Unit and end-to-end tests for the refactored multi-camera URDF IPM & LiDAR pipeline."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ipm_pipeline import (
    CameraConfig,
    CameraExtrinsics,
    CameraIntrinsics,
    FusedTrajectory,
    GPSData,
    IMUData,
    IPMGridAccumulator,
    PointCloudStreamWriter,
    Transform3D,
    URDFTree,
    build_camera_config,
    build_sensor_rig_from_urdf,
    collapse_multiple_layers,
    load_labeled_pointcloud,
    load_pcd_xyzi,
    resolve_camera_intrinsics,
    rot_x,
    rot_y,
    rot_z,
    segment_and_stitch_pointclouds,
    segment_ground_ransac_csf,
    statistical_outlier_removal,
    stylize_green_black,
)
from ipm_pipeline.io.calibration import _extract_intrinsics_from_dict, _parse_yaml_fallback

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_URDF = """<?xml version="1.0"?>
<robot name="rover">
  <link name="base_footprint"/>
  <link name="base_link"/>
  <link name="gps_link"/>
  <link name="imu_link"/>
  <link name="livox_frame"/>
  <link name="zedxone_camera_link"/>
  <link name="zedxone_camera_optical_frame"/>

  <joint name="base_footprint_joint" type="fixed">
    <parent link="base_link"/>
    <child link="base_footprint"/>
    <origin xyz="0.0 0.0 -0.10" rpy="0 0 0"/>
  </joint>

  <joint name="gps_link_joint" type="fixed">
    <parent link="base_link"/>
    <child link="gps_link"/>
    <origin xyz="-0.62 0.32 0.52" rpy="0 0 0"/>
  </joint>

  <joint name="imu_link_joint" type="fixed">
    <parent link="base_link"/>
    <child link="imu_link"/>
    <origin xyz="-0.2445 0.0 0.48" rpy="0 0 1.5707963267948966"/>
  </joint>

  <joint name="livox_frame_joint" type="fixed">
    <parent link="base_link"/>
    <child link="livox_frame"/>
    <origin xyz="0.0 0.0 0.52" rpy="-0.5235987756 0 -1.5707963"/>
  </joint>

  <joint name="zedxone_camera_joint" type="fixed">
    <parent link="base_link"/>
    <child link="zedxone_camera_link"/>
    <origin xyz="0.0 0.0 0.42" rpy="0 0.2617993878 0"/>
  </joint>

  <joint name="zedxone_optical_joint" type="fixed">
    <parent link="zedxone_camera_link"/>
    <child link="zedxone_camera_optical_frame"/>
    <origin xyz="0 0 0" rpy="-1.5707963267948966 0 -1.5707963267948966"/>
  </joint>
</robot>
"""


def _write_synthetic_dataset(root: Path) -> tuple[Path, Path, Path, Path]:
    """Create a synthetic dataset with GPS, IMU, LiDAR, URDF, and separate left/right masks."""
    data_dir = root / "dataset"
    left_dir = root / "masks_left"
    right_dir = root / "masks_right"
    out_dir = root / "output"
    for d in (data_dir / "gps", data_dir / "imu", data_dir / "lidar", data_dir / "camera_info", left_dir, right_dir):
        d.mkdir(parents=True, exist_ok=True)

    urdf_path = root / "rover.urdf"
    urdf_path.write_text(SAMPLE_URDF, encoding="utf-8")

    intrinsics = {
        "image_width": 640,
        "image_height": 480,
        "cameras": {
            "left": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
            "right": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
        },
    }
    (data_dir / "camera_info" / "intrinsics_vggt.json").write_text(json.dumps(intrinsics), encoding="utf-8")

    t0 = 1700000000.0
    duration = 12.0
    speed = 2.0  # m/s moving East (yaw = 0)
    lat0, lon0 = 13.0, 77.5
    m_per_deg_lon = 111319.49 * math.cos(math.radians(lat0))

    with (data_dir / "gps" / "gps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ns", "latitude", "longitude", "altitude"])
        for i in range(int(duration * 10) + 1):
            t = t0 + i * 0.1
            east_m = speed * (t - t0)
            lon = lon0 + east_m / m_per_deg_lon
            w.writerow([int(round(t * 1e9)), f"{lat0:.9f}", f"{lon:.9f}", "900.0"])

    with (data_dir / "imu" / "imu.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ns", "angular_x", "angular_y", "angular_z", "orientation_x", "orientation_y", "orientation_z", "orientation_w"])
        qz = math.sin(math.pi / 4.0)
        qw = math.cos(math.pi / 4.0)
        for i in range(int(duration * 100) + 1):
            t = t0 + i * 0.01
            w.writerow([int(round(t * 1e9)), "0.0", "0.0", "0.0", "0.0", "0.0", f"{qz:.8f}", f"{qw:.8f}"])

    mask_img = np.zeros((480, 640), dtype=np.uint8)
    mask_img[120:, :] = 255
    for i in range(1, 21):
        t = t0 + i * 0.5
        ts_ns = int(round(t * 1e9))
        cv2.imwrite(str(left_dir / f"{i:06d}_{ts_ns}.png"), mask_img)
        cv2.imwrite(str(right_dir / f"{i:06d}_{ts_ns}.png"), mask_img)

    # Write ASCII .pcd scans in livox_frame (inverted back from base_link z=-0.62 ground)
    tree = URDFTree.from_file(urdf_path)
    t_livox_base = tree.get_transform("base_link", "livox_frame").inverse()

    xs = np.linspace(2.0, 12.0, 21, dtype=np.float64)
    ys = np.linspace(-3.0, 3.0, 13, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    gx_f, gy_f = gx.ravel(), gy.ravel()
    gz_base = np.where(np.abs(gy_f) >= 2.8, 0.5, -0.10)
    pts_base = np.column_stack((gx_f, gy_f, gz_base))
    pts_livox = t_livox_base.apply(pts_base)
    gi_f = np.full(len(pts_livox), 40.0)

    for i in range(1, 11):
        t = t0 + i * 1.0
        ts_ns = int(round(t * 1e9))
        pcd_path = data_dir / "lidar" / f"{i:06d}_{ts_ns}.pcd"
        header = (
            "# .PCD v0.7 - Point Cloud Data file format\n"
            "VERSION 0.7\n"
            "FIELDS x y z intensity\n"
            "SIZE 4 4 4 4\n"
            "TYPE F F F F\n"
            "COUNT 1 1 1 1\n"
            f"WIDTH {len(pts_livox)}\n"
            "HEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {len(pts_livox)}\n"
            "DATA ascii\n"
        )
        lines = [f"{r[0]:.3f} {r[1]:.3f} {r[2]:.3f} {inten:.1f}" for r, inten in zip(pts_livox, gi_f)]
        pcd_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")

    return data_dir, left_dir, right_dir, out_dir


class TestRefactoredPipeline(unittest.TestCase):
    def test_ros_yaml_camera_info_loading_and_autodiscovery(self) -> None:
        sample_yaml = """\
image_width: 1920
image_height: 1200
camera_name: zed_left_optical_frame
camera_matrix:
  rows: 3
  cols: 3
  data:
  - 678.6370849609375
  - 0.0
  - 973.399169921875
  - 0.0
  - 724.65673828125
  - 627.1817626953125
  - 0.0
  - 0.0
  - 1.0
"""
        parsed = _parse_yaml_fallback(sample_yaml)
        w, h, fx, fy, cx, cy = _extract_intrinsics_from_dict(parsed, "left", 640, 480)
        self.assertEqual((w, h), (1920, 1200))
        self.assertAlmostEqual(fx, 678.6370849609375, places=6)
        self.assertAlmostEqual(fy, 724.65673828125, places=6)
        self.assertAlmostEqual(cx, 973.399169921875, places=6)
        self.assertAlmostEqual(cy, 627.1817626953125, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "zed_left").mkdir()
            (data_dir / "zed_left" / "camera_info.yaml").write_text(sample_yaml, encoding="utf-8")
            intr = resolve_camera_intrinsics("left", data_dir=data_dir)
            self.assertEqual((intr.width, intr.height), (1920, 1200))
            self.assertAlmostEqual(intr.fx, 678.6370849609375, places=6)
            self.assertAlmostEqual(intr.fy, 724.65673828125, places=6)

    def test_urdf_shared_camera_base_and_livox_frame(self) -> None:
        tree = URDFTree.from_xml_string(SAMPLE_URDF)
        t_fp_cam = tree.get_transform("base_footprint", "zedxone_camera_link")
        self.assertTrue(np.allclose(t_fp_cam.t, [0.0, 0.0, 0.52], atol=1e-6))

        with tempfile.TemporaryDirectory() as tmp:
            urdf_file = Path(tmp) / "rover.urdf"
            urdf_file.write_text(SAMPLE_URDF, encoding="utf-8")
            rig = build_sensor_rig_from_urdf(urdf_file, camera_names=("left", "right"), stereo_baseline_m=0.12)
            rig_opt = build_sensor_rig_from_urdf(
                urdf_file,
                camera_names=("left",),
                camera_link="zedxone_camera_optical_frame",
            )
            cfg_left = build_camera_config("left", rig, frame_convention="ros")
            cfg_right = build_camera_config("right", rig, frame_convention="ros")
            cfg_opt = build_camera_config("left", rig_opt, frame_convention="optical")

            self.assertAlmostEqual(cfg_left.height_above_ground, 0.52, places=6)
            self.assertAlmostEqual(cfg_left.gps_to_cam_fwd, 0.62, places=6)
            self.assertAlmostEqual(cfg_left.gps_to_cam_left, -0.32 + 0.06, places=6)
            self.assertAlmostEqual(cfg_right.gps_to_cam_left, -0.32 - 0.06, places=6)
            self.assertTrue(
                np.allclose(cfg_left.extrinsics.r_base_opt, cfg_opt.extrinsics.r_base_opt, atol=1e-6)
            )
            # Verify livox_frame transform resolved with -30 deg roll, -90 deg yaw
            self.assertTrue(np.allclose(rig.T_base_lidar.t, [0.0, 0.0, 0.52], atol=1e-6))
            self.assertFalse(np.allclose(rig.T_base_lidar.R, np.eye(3)))

    def test_pure_fusion_from_arrays_with_rotated_imu(self) -> None:
        t0 = 1700000000.0
        t_gps = t0 + np.arange(0, 50) * 0.2
        m_per_deg = 111319.49
        east_m = 2.0 * (t_gps - t0) * math.cos(math.radians(45.0))
        north_m = 2.0 * (t_gps - t0) * math.sin(math.radians(45.0))
        lon = 77.5 + east_m / (m_per_deg * math.cos(math.radians(13.0)))
        lat = 13.0 + north_m / m_per_deg
        gps = GPSData(t_gps, lat, lon, np.zeros_like(t_gps))

        t_imu = t0 + np.arange(0, 1000) * 0.01
        ang = np.zeros((len(t_imu), 3), dtype=np.float64)
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (len(t_imu), 1))
        imu = IMUData(t_imu, ang, quat)

        traj = FusedTrajectory.from_arrays(gps, imu, r_base_imu=rot_z(math.pi / 2.0))
        _, _, yaw, _, _ = traj.pose_at(t0 + 5.0)
        self.assertAlmostEqual(math.degrees(yaw), 45.0, delta=1.0)

    def test_ros_csv_no_orientation_uses_complementary_tilt(self) -> None:
        from ipm_pipeline import load_fused_trajectory

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "gps").mkdir()
            (data_dir / "imu").mkdir()

            t0 = 1797154602.0
            m_per_deg = 111319.49
            with (data_dir / "gps" / "data.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp_ns", "sec", "nanosec", "status", "latitude", "longitude", "altitude"])
                for i in range(50):
                    t = t0 + i * 0.2
                    lon = 77.5 + (1.0 * (t - t0)) / (m_per_deg * math.cos(math.radians(13.12)))
                    w.writerow([int(round(t * 1e9)), int(t), int((t % 1) * 1e9), 0, 13.12, lon, 817.0])

            # Simulate a 3 deg pitch-down bump around t = 5.0s with dummy orientation=[0,0,0,1] & cov=-1
            with (data_dir / "imu" / "data.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "timestamp_ns", "orientation_x", "orientation_y", "orientation_z", "orientation_w",
                    "orientation_covariance", "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
                    "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z",
                ])
                prev_pitch = 0.0
                for i in range(1000):
                    t = t0 + i * 0.01
                    pitch_rad = math.radians(3.0) * math.exp(-0.5 * ((t - t0 - 5.5) / 0.6) ** 2)
                    gy = (pitch_rad - prev_pitch) / 0.01 if i > 0 else 0.0
                    prev_pitch = pitch_rad
                    ax = -9.81 * math.sin(pitch_rad)
                    az = 9.81 * math.cos(pitch_rad)
                    w.writerow([
                        int(round(t * 1e9)), 0.0, 0.0, 0.0, 1.0,
                        "[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]",
                        0.0, gy, 0.0, ax, 0.0, az,
                    ])

            traj = load_fused_trajectory(data_dir)
            _, _, _, roll_flat, pitch_flat = traj.pose_at(t0 + 2.0)
            _, _, _, roll_bump, pitch_bump = traj.pose_at(t0 + 5.5)
            self.assertAlmostEqual(roll_flat, 0.0, places=3)
            self.assertAlmostEqual(roll_bump, 0.0, places=3)
            self.assertAlmostEqual(pitch_bump - pitch_flat, math.radians(3.0), delta=math.radians(0.25))

    def test_cli_requires_explicit_paths(self) -> None:
        for script in ("run_full_pipeline.py", "build_campus_ipm_map.py", "lidar_topdown_overlay.py", "segment_lidar_ground_plane.py"):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"{script} should fail without required paths")

    def test_end_to_end_multi_camera_urdf_pipeline_and_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, left_dir, right_dir, out_dir = _write_synthetic_dataset(root)
            urdf_path = root / "rover.urdf"

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_full_pipeline.py"),
                    "--data-dir", str(data_dir),
                    "--left-masks", str(left_dir),
                    "--right-masks", str(right_dir),
                    "--urdf", str(urdf_path),
                    "--stereo-baseline", "0.12",
                    "--output-dir", str(out_dir),
                    "--debug-dir", str(out_dir / "debug"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)

            ipm_png = out_dir / "ipm_road_map_green.png"
            ipm_meta = out_dir / "ipm_road_map_metadata.json"
            lidar_png = out_dir / "lidar_topdown_map.png"
            overlay_png = out_dir / "lidar_ipm_overlay.png"
            lidar_meta = out_dir / "lidar_topdown_metadata.json"
            for p in (ipm_png, ipm_meta, lidar_png, overlay_png, lidar_meta, out_dir / "debug" / "ipm_green_with_track.png"):
                self.assertTrue(p.is_file(), f"Missing expected output: {p}")

            meta = json.loads(ipm_meta.read_text(encoding="utf-8"))
            self.assertIn("left", meta["cameras"])
            self.assertIn("right", meta["cameras"])
            self.assertGreater(meta["cameras"]["left"]["frames_used"], 0)
            self.assertGreater(meta["cameras"]["right"]["frames_used"], 0)

            stitched_pcd = out_dir / "segmented_stitched_lidar.pcd"
            raw_ground_pcd = out_dir / "ground_plane_raw.pcd"
            cleaned_ground_pcd = out_dir / "ground_plane_cleaned.pcd"
            seg = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "segment_lidar_ground_plane.py"),
                    "--data-dir", str(data_dir),
                    "--urdf", str(urdf_path),
                    "--output-dir", str(out_dir),
                    "--voxel-size", "0.2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(seg.returncode, 0, msg=seg.stdout + "\n" + seg.stderr)
            for p in (stitched_pcd, raw_ground_pcd, cleaned_ground_pcd):
                self.assertTrue(p.is_file(), f"Missing segmentation output: {p}")
            pts = load_pcd_xyzi(stitched_pcd)
            self.assertGreater(len(pts), 50)
            seg_meta = json.loads((out_dir / "segmented_stitched_lidar_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(seg_meta["sor_enabled"])
            self.assertIsNone(seg_meta["z_max_m"])
            self.assertAlmostEqual(seg_meta["ground_z_max_m"], 0.12, places=4)

            standalone_out = root / "standalone_out"
            b_res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "build_campus_ipm_map.py"),
                    "--data-dir", str(data_dir),
                    "--left-masks", str(left_dir),
                    "--right-masks", str(right_dir),
                    "--urdf", str(urdf_path),
                    "--output-dir", str(standalone_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(b_res.returncode, 0, msg=b_res.stdout + "\n" + b_res.stderr)
            self.assertTrue((standalone_out / "ipm_road_map_green.png").is_file())

            l_res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "lidar_topdown_overlay.py"),
                    "--pcd", str(stitched_pcd),
                    "--output-dir", str(standalone_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(l_res.returncode, 0, msg=l_res.stdout + "\n" + l_res.stderr)
            self.assertTrue((standalone_out / "lidar_ipm_overlay.png").is_file())
            self.assertTrue((standalone_out / "lidar_ipm_overlay.pcd").is_file())

    def test_mixed_dtype_livox_binary_pcd_and_mismatched_counts(self) -> None:
        dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
            ("tag", "u1"), ("line", "u1"), ("timestamp", "<f8"),
        ], align=False)
        pts = np.zeros(5, dtype=dt)
        pts["x"] = [1.0, 2.0, 3.0, 4.0, 5.0]
        pts["y"] = [-1.0, 0.0, 1.0, 0.5, -0.5]
        pts["z"] = [-0.5, -0.5, 0.2, 0.3, -0.4]
        pts["intensity"] = [10.0, 20.0, 30.0, 40.0, 50.0]
        pts["tag"] = 16
        pts["line"] = [0, 1, 2, 3, 0]
        pts["timestamp"] = 1797154602.8e9

        with tempfile.TemporaryDirectory() as tmp:
            pcd_path = Path(tmp) / "livox_sample.pcd"
            header = (
                "# .PCD v0.7 - Point Cloud Data file format\n"
                "VERSION 0.7\n"
                "FIELDS x y z intensity tag line timestamp\n"
                "SIZE 4 4 4 4 1 1 8\n"
                "TYPE F F F F U U F\n"
                "COUNT 1 1 1 1 1 1 1\n"
                "WIDTH 5\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                "POINTS 5\n"
                "DATA binary\n"
            ).encode("ascii")
            pcd_path.write_bytes(header + pts.tobytes())
            loaded = load_pcd_xyzi(pcd_path)
            self.assertEqual(loaded.shape, (5, 4))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertTrue(np.allclose(loaded[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0]))
            self.assertTrue(np.allclose(loaded[:, 3], [10.0, 20.0, 30.0, 40.0, 50.0]))

    def test_bev_projection_rejects_horizon_spikes_and_preserves_width(self) -> None:
        w, h = 1280, 720
        fx, fy, cx, cy = 700.0, 700.0, 640.0, 360.0
        t_bc = Transform3D.from_xyz_rpy((0.3, 0.0, 0.38), (0.0, math.radians(12.0), 0.0))
        t_bg = Transform3D.from_xyz_rpy((-0.5, 0.0, 0.45), (0.0, 0.0, 0.0))
        extr = CameraExtrinsics.from_transforms(t_bc, t_bg, height_above_ground=0.48, frame_convention="ros")
        cfg = CameraConfig("left", CameraIntrinsics(w, h, fx, fy, cx, cy), extr)

        def dist_to_centerline(we: np.ndarray, wn: np.ndarray) -> np.ndarray:
            dy = 0.4 * np.cos(we / 10.0)
            return np.abs(wn - 4.0 * np.sin(we / 10.0)) / np.hypot(1.0, dy)

        acc = IPMGridAccumulator(-5.0, 40.0, -12.0, 14.0, 0.05)
        u_px, v_px = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        ray_opt = np.stack([(u_px - cx) / fx, (v_px - cy) / fy, np.ones_like(u_px)], axis=-1)
        rng = np.random.default_rng(11)

        for i in range(80):
            e_t = i * 0.35
            n_t = 4.0 * math.sin(e_t / 10.0)
            yaw_t = math.atan2(0.4 * math.cos(e_t / 10.0), 1.0)
            r_wo = rot_z(yaw_t) @ cfg.extrinsics.effective_r_base_opt()
            ray_w = ray_opt @ r_wo.T
            cam_e = e_t + math.cos(yaw_t) * cfg.gps_to_cam_fwd - math.sin(yaw_t) * cfg.gps_to_cam_left
            cam_n = n_t + math.sin(yaw_t) * cfg.gps_to_cam_fwd + math.cos(yaw_t) * cfg.gps_to_cam_left
            hit = ray_w[:, :, 2] < -1e-3
            t_hit = np.where(hit, -cfg.height_above_ground / np.minimum(ray_w[:, :, 2], -1e-3), 0.0)
            we_h = cam_e + t_hit * ray_w[:, :, 0]
            wn_h = cam_n + t_hit * ray_w[:, :, 1]
            mask = (hit & (t_hit > 0) & (t_hit < 25.0) & (dist_to_centerline(we_h, wn_h) <= 2.0)).astype(np.uint8) * 255
            if i % 4 == 0:
                # Inject spurious horizon spikes that old grazing projection smeared outward
                mask[345:375, 220:260] = 255
            acc.add_observation(
                mask,
                (e_t + rng.normal(0.0, 0.1), n_t + rng.normal(0.0, 0.1), yaw_t, 0.0, 0.0),
                cfg,
                1.5,
                13.5,
                11.0,
                use_dyn_attitude=True,
                max_gsd_m=0.25,
            )

        prob, seen, r0, c0 = acc.crop_observed(pad_px=20)
        green = stylize_green_black(prob, seen)
        road_bin = green[:, :, 1] >= 98
        rows, cols = np.indices(road_bin.shape)
        spec = acc.grid_spec_for_crop(r0, c0, 80, *road_bin.shape)
        we_g = spec.east_min_m + cols * 0.05
        wn_g = spec.north_max_m - rows * 0.05
        d_all = dist_to_centerline(we_g, wn_g)
        roi = (we_g >= 5.0) & (we_g <= 23.0)
        gt = (d_all <= 2.0) & roi
        pred = road_bin & roi
        iou = float((pred & gt).sum()) / float((pred | gt).sum())
        max_spike = float(d_all[pred].max() - 2.0)
        self.assertGreater(iou, 0.94)
        self.assertLess(max_spike, 0.30)

    def test_sor_and_full_building_height_and_sidewalk_cutoff(self) -> None:
        # 1) Direct SOR verification
        rng = np.random.default_rng(42)
        dense_ground = np.column_stack((
            rng.uniform(0.0, 10.0, 300),
            rng.uniform(-2.0, 2.0, 300),
            rng.normal(0.0, 0.01, 300),
        )).astype(np.float32)
        outliers = np.array([[25.0, 25.0, 0.0], [-15.0, 18.0, 0.05]], dtype=np.float32)
        inliers = statistical_outlier_removal(np.vstack((dense_ground, outliers)), mean_k=20, std_dev_mul=1.0)
        self.assertFalse(inliers[-1])
        self.assertFalse(inliers[-2])
        self.assertGreater(int(inliers[:300].sum()), 250)

        # 2) Full building height (z = 22.0m), sidewalk (z = 0.18m > ground_z_max=0.12), separate SOR clouds
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, left_dir, right_dir, out_dir = _write_synthetic_dataset(root)
            urdf_path = root / "rover.urdf"
            tree = URDFTree.from_file(urdf_path)
            t_livox_base = tree.get_transform("base_link", "livox_frame").inverse()

            # Add sidewalk points (z_rel = 0.18m inside y in [-2, 2]) and tall building points (z_rel = 22.0m)
            # plus a far isolated ground-height outlier inside the drivable lane area
            xs = np.linspace(2.0, 12.0, 21)
            ys = np.linspace(-2.0, 2.0, 13)
            gx, gy = np.meshgrid(xs, ys)
            pts_road = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, -0.10)))
            pts_sidewalk = np.column_stack((np.linspace(3.0, 8.0, 30), np.full(30, 1.5), np.full(30, 0.08)))
            pts_building = np.column_stack((np.full(20, 6.0), np.full(20, 3.5), np.linspace(0.5, 21.9, 20)))
            pts_outlier = np.array([[10.0, 0.0, -0.10]])
            all_base = np.vstack((pts_road, pts_sidewalk, pts_building, pts_outlier))
            all_livox = t_livox_base.apply(all_base)

            for pcd_file in sorted((data_dir / "lidar").glob("*.pcd")):
                header = (
                    "# .PCD v0.7 - Point Cloud Data file format\n"
                    "VERSION 0.7\n"
                    "FIELDS x y z intensity\n"
                    "SIZE 4 4 4 4\n"
                    "TYPE F F F F\n"
                    "COUNT 1 1 1 1\n"
                    f"WIDTH {len(all_livox)}\n"
                    "HEIGHT 1\n"
                    "VIEWPOINT 0 0 0 1 0 0 0\n"
                    f"POINTS {len(all_livox)}\n"
                    "DATA ascii\n"
                )
                lines = [f"{r[0]:.3f} {r[1]:.3f} {r[2]:.3f} 40.0" for r in all_livox]
                pcd_file.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "build_campus_ipm_map.py"),
                    "--data-dir", str(data_dir),
                    "--left-masks", str(left_dir),
                    "--right-masks", str(right_dir),
                    "--urdf", str(urdf_path),
                    "--stereo-baseline", "0.12",
                    "--output-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)

            rig = build_sensor_rig_from_urdf(urdf_path, camera_names=(), require_lidar=True)
            from ipm_pipeline import load_fused_trajectory

            traj = load_fused_trajectory(data_dir, rig=rig)
            stitched = out_dir / "stream_stitched.pcd"
            raw_gp = out_dir / "stream_raw_gp.pcd"
            clean_gp = out_dir / "stream_clean_gp.pcd"
            meta = segment_and_stitch_pointclouds(
                lidar_dir=data_dir / "lidar",
                rig=rig,
                traj=traj,
                ipm_map_path=out_dir / "ipm_road_map_green.png",
                ipm_meta_path=out_dir / "ipm_road_map_metadata.json",
                output_path=stitched,
                ground_only_path=clean_gp,
                raw_ground_path=raw_gp,
                ground_z_max=0.12,
                z_max=None,
                voxel_size=0.0,
                sor_mean_k=20,
                sor_std_mul=1.0,
            )
            self.assertGreaterEqual(meta["sor_removed_points"], 0)
            s_xyz, _, s_lbl, _ = load_labeled_pointcloud(stitched)
            g_xyz, _, g_lbl, _ = load_labeled_pointcloud(clean_gp)
            self.assertTrue(raw_gp.is_file())
            self.assertTrue(clean_gp.is_file())
            # Full building height (~22.0m relative to ground z=-0.10) is preserved
            self.assertGreater(float(s_xyz[:, 2].max()), 20.0)
            # Sidewalk (z_rel = 0.18m > 0.12m) is NOT labeled as ground plane
            gp_pts = s_xyz[s_lbl == 1]
            self.assertLessEqual(float(gp_pts[:, 2].max()), 0.1201)
            self.assertEqual(len(gp_pts), len(g_xyz))
            self.assertTrue(np.all(g_lbl == 1))

    def test_overlay_masks_on_images_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks_dir = root / "masks"
            orig_dir = root / "original"
            out_dir = root / "out"
            masks_dir.mkdir()
            orig_dir.mkdir()

            orig_img = np.full((120, 160, 3), 40, dtype=np.uint8)
            cv2.imwrite(str(orig_dir / "000001_1700000000.jpg"), orig_img)
            cv2.imwrite(str(orig_dir / "000002_1700000001.png"), orig_img)

            mask = np.zeros((60, 80), dtype=np.uint8)
            mask[20:40, 20:60] = 255
            cv2.imwrite(str(masks_dir / "000001_1700000000.png"), mask)
            cv2.imwrite(str(masks_dir / "000002_1700000001_mask.png"), mask)

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "overlay_masks_on_images.py"),
                    "--masks", str(masks_dir),
                    "--original", str(orig_dir),
                    "--output", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            out1 = cv2.imread(str(out_dir / "000001_1700000000.jpg"))
            out2 = cv2.imread(str(out_dir / "000002_1700000001.png"))
            self.assertIsNotNone(out1)
            self.assertIsNotNone(out2)
            self.assertEqual(out1.shape, orig_img.shape)
            # Center pixel in masked region should have green channel boosted
            self.assertGreater(int(out1[60, 80, 1]), int(out1[60, 80, 2]))
            # Unmasked corner should remain unchanged
            self.assertTrue(np.array_equal(out2[5, 5], [40, 40, 40]))

    def test_clean_lidar_directory_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lidar_dir = root / "scans"
            lidar_dir.mkdir()
            out_pcd = root / "cleaned_single.pcd"

            # Create 3 overlapping scans with:
            # - bunched ground points + 3 stacked ground layers (z=0.0, 0.06, 0.14)
            # - a 15m tall vertical building wall at y=4.0 (must NOT be collapsed)
            # - distant floating outlier points
            gx, gy = np.meshgrid(np.linspace(0.0, 4.0, 41), np.linspace(-1.5, 1.5, 31))
            wx, wz = np.meshgrid(np.linspace(0.0, 4.0, 21), np.linspace(0.2, 15.0, 40))
            wall_xyz = np.column_stack((wx.ravel(), np.full(wx.size, 4.0), wz.ravel()))

            for idx, z_layer in enumerate((0.0, 0.06, 0.14)):
                road_xyz = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, z_layer)))
                # Add bunched duplicates inside the first scan
                if idx == 0:
                    bunched = road_xyz[:200] + np.array([0.005, 0.005, 0.002])
                    scan_xyz = np.vstack((road_xyz, bunched, wall_xyz, [[50.0, 50.0, 3.0]])).astype(np.float32)
                else:
                    scan_xyz = np.vstack((road_xyz, wall_xyz)).astype(np.float32)
                inten = np.full(len(scan_xyz), 30.0, dtype=np.float32)
                lbl = np.zeros(len(scan_xyz), dtype=np.uint32)
                rgb = np.full((len(scan_xyz), 3), 255, dtype=np.uint8)
                with PointCloudStreamWriter(lidar_dir / f"scan_{idx:03d}.pcd") as sw:
                    sw.write_chunk(scan_xyz, inten, lbl, rgb)

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "clean_lidar_data.py"),
                    "--lidar-dir", str(lidar_dir),
                    "--output", str(out_pcd),
                    "--voxel-size", "0.10",
                    "--sor-mean-k", "20",
                    "--sor-std-mul", "1.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            self.assertTrue(out_pcd.is_file())
            xyz, _, _, _ = load_labeled_pointcloud(out_pcd)
            # Outlier at (50, 50, 3) removed
            self.assertLess(float(xyz[:, 0].max()), 10.0)
            # Tall building wall (z=15m) preserved
            self.assertGreater(float(xyz[:, 2].max()), 14.0)
            # Multi-layer ground (z < 1m) collapsed to significantly fewer points than 3 stacked layers
            road_pts = xyz[xyz[:, 2] < 1.0]
            self.assertLess(len(road_pts), 1200)

    def test_clean_gps_altitude_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "gps.csv"
            out_csv = root / "gps_cleaned.csv"
            t0 = 1700000000.0
            lat_strs, lon_strs, true_alts = [], [], []
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp_ns", "latitude", "longitude", "altitude", "status"])
                for i in range(300):
                    t = t0 + i * 0.1
                    lat_s = f"{13.100000000 + i * 1e-6:.9f}"
                    lon_s = f"{77.500000000 + i * 1e-6:.9f}"
                    true_alt = 817.0 + 0.02 * (i * 0.1)
                    alt = true_alt
                    if 40 <= i < 70:
                        alt += 8.0
                    elif 140 <= i < 200:
                        alt += 12.0
                    elif 240 <= i < 255:
                        alt -= 5.0
                    elif i == 275:
                        alt += 9.0
                    lat_strs.append(lat_s)
                    lon_strs.append(lon_s)
                    true_alts.append(true_alt)
                    w.writerow([int(round(t * 1e9)), lat_s, lon_s, f"{alt:.4f}", "0"])

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "clean_gps_altitude.py"),
                    "--input", str(in_csv),
                    "--output", str(out_csv),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            self.assertTrue(out_csv.is_file())
            with out_csv.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))[1:]
            self.assertEqual([r[1] for r in rows], lat_strs)
            self.assertEqual([r[2] for r in rows], lon_strs)
            cleaned_alts = np.array([float(r[3]) for r in rows])
            self.assertLess(float(np.abs(cleaned_alts - np.array(true_alts)).max()), 0.05)

    def test_ransac_and_inverted_cloth_ground_segmentation(self) -> None:
        rng = np.random.default_rng(7)
        gx, gy = np.meshgrid(np.linspace(-20.0, 20.0, 65), np.linspace(-12.0, 12.0, 40))
        gx, gy = gx.ravel(), gy.ravel()
        gz = 0.04 * gx + 0.02 * np.sin(0.2 * gx) + rng.normal(0.0, 0.015, size=len(gx))

        curb_mask = np.abs(gy) > 5.0
        gz[curb_mask] += 0.22

        bldg_x = rng.uniform(-18.0, 18.0, 400)
        bldg_y = np.where(rng.random(400) > 0.5, rng.uniform(8.2, 11.5, 400), rng.uniform(-11.5, -8.2, 400))
        bldg_z = 0.04 * bldg_x + rng.uniform(0.3, 12.0, 400)

        pts = np.vstack([
            np.column_stack([gx, gy, gz]),
            np.column_stack([bldg_x, bldg_y, bldg_z]),
            np.array([[0.0, 0.0, -5.0]]),
        ]).astype(np.float32)

        is_ground, _, stats = segment_ground_ransac_csf(pts)
        n_base = len(gx)
        self.assertGreater(float(is_ground[:n_base][~curb_mask].mean()), 0.96)
        self.assertLess(float(is_ground[:n_base][curb_mask].mean()), 0.05)
        self.assertLess(float(is_ground[n_base:-1].mean()), 0.02)
        self.assertFalse(bool(is_ground[-1]))
        self.assertGreater(stats["tiles_fitted"], 0)

    def test_csf_ignores_subground_reflections_without_road_holes(self) -> None:
        rng = np.random.default_rng(19)
        rx, ry = np.meshgrid(np.linspace(0.0, 24.0, 49), np.linspace(-5.0, 5.0, 21))
        rx, ry = rx.ravel(), ry.ravel()
        rz = 0.02 * rx + rng.normal(0.0, 0.01, size=len(rx))
        # Inject clustered sub-ground multi-path reflections (-0.25 to -0.65 m below asphalt)
        noise_x = rng.uniform(2.0, 22.0, 120)
        noise_y = rng.uniform(-4.0, 4.0, 120)
        noise_z = 0.02 * noise_x - rng.uniform(0.25, 0.65, 120)
        pts = np.vstack([np.column_stack([rx, ry, rz]), np.column_stack([noise_x, noise_y, noise_z])]).astype(np.float32)

        is_ground, _, _ = segment_ground_ransac_csf(pts)
        self.assertGreater(float(is_ground[: len(rx)].mean()), 0.98)
        self.assertEqual(int(is_ground[len(rx) :].sum()), 0)

    def test_single_pcd_overlay_colors_ground_green_and_rest_blue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output"
            out_dir.mkdir(parents=True, exist_ok=True)

            # Build a synthetic green IPM road map: road stripe for y in [-3, +3], x in [0, 30]
            ipm_h, ipm_w = 400, 700
            res = 0.05
            east_min, north_max = -2.0, 10.0
            ipm_img = np.zeros((ipm_h, ipm_w, 3), dtype=np.uint8)
            for row in range(ipm_h):
                wn = north_max - row * res
                if -3.0 <= wn <= 3.0:
                    ipm_img[row, 40:640] = (94, 197, 34)  # BGR of #22C55E
            cv2.imwrite(str(out_dir / "ipm_road_map_green.png"), ipm_img)
            (out_dir / "ipm_road_map_metadata.json").write_text(
                json.dumps({"east_min_m": east_min, "north_max_m": north_max, "resolution_m_per_px": res}),
                encoding="utf-8",
            )

            # Build single ENU .pcd with road (y in [-3,3]), off-road grass ground (y in [3.5,6]), and building wall (z=1..9m)
            rx, ry = np.meshgrid(np.linspace(1.0, 28.0, 55), np.linspace(-6.0, 6.0, 25))
            rx, ry = rx.ravel(), ry.ravel()
            rz = 0.03 * rx
            bx = np.linspace(2.0, 27.0, 60)
            by = np.full_like(bx, 1.5)  # directly overlapping road XY, but high Z (overhang / pole / bridge)
            bz = 0.03 * bx + np.linspace(1.0, 9.0, 60)

            all_xyz = np.vstack([np.column_stack([rx, ry, rz]), np.column_stack([bx, by, bz])]).astype(np.float32)
            in_pcd = root / "scene.pcd"
            with PointCloudStreamWriter(in_pcd) as pw:
                pw.write_chunk(
                    all_xyz,
                    np.ones(len(all_xyz), dtype=np.float32),
                    np.zeros(len(all_xyz), dtype=np.uint32),
                    np.full((len(all_xyz), 3), 255, dtype=np.uint8),
                )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "lidar_topdown_overlay.py"),
                    "--pcd", str(in_pcd),
                    "--output-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            out_pcd = out_dir / "lidar_ipm_overlay.pcd"
            self.assertTrue(out_pcd.is_file())
            self.assertTrue((out_dir / "lidar_topdown_map.png").is_file())
            self.assertTrue((out_dir / "lidar_ipm_overlay.png").is_file())

            ox, _, ol, orgb = load_labeled_pointcloud(out_pcd)
            road_ground = (ox[:, 1] >= -2.9) & (ox[:, 1] <= 2.9) & (np.abs(ox[:, 2] - 0.03 * ox[:, 0]) < 0.05)
            off_road_ground = (np.abs(ox[:, 1]) > 3.2) & (np.abs(ox[:, 2] - 0.03 * ox[:, 0]) < 0.05)
            overhang = (ox[:, 2] - 0.03 * ox[:, 0]) > 0.5

            self.assertTrue(np.all(ol[road_ground] == 1))
            self.assertTrue(np.all(ol[off_road_ground] == 0))
            self.assertTrue(np.all(ol[overhang] == 0))

            # Green (#22C55E -> G > R, G > B) on intersected road-ground; blue (B > G, B > R) on rest
            self.assertTrue(np.all((orgb[ol == 1, 1] > orgb[ol == 1, 0]) & (orgb[ol == 1, 1] > orgb[ol == 1, 2])))
            self.assertTrue(np.all((orgb[ol == 0, 2] > orgb[ol == 0, 0]) & (orgb[ol == 0, 2] > orgb[ol == 0, 1])))

    def test_play_gocart_mouse_orbit_extrinsic(self) -> None:
        import play_gocart_in_lidar as pg

        front = np.array([-1.0, 0.0, 0.35], dtype=np.float64)
        front /= np.linalg.norm(front)
        right = np.cross(np.array([0.0, 0.0, 1.0]), front)
        right /= np.linalg.norm(right)
        up = np.cross(front, right)
        up /= np.linalg.norm(up)

        dist = 10.0
        cam_pos = -dist * front
        R0 = np.vstack((right, -up, front))
        E0 = np.eye(4, dtype=np.float64)
        E0[:3, :3] = R0
        E0[:3, 3] = -R0 @ cam_pos

        # Horizontal orbit keeps height constant, preserves pivot distance, and keeps horizon flat
        E_h = pg.orbit_camera_extrinsic(E0, dist, 150.0, 0.0)
        c_h = -E_h[:3, :3].T @ E_h[:3, 3]
        self.assertAlmostEqual(float(c_h[2]), float(cam_pos[2]), places=6)
        self.assertAlmostEqual(float(E_h[0, 2]), 0.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(c_h + dist * E_h[2, :3])), 0.0, places=5)

        # Vertical orbit adjusts elevation smoothly while keeping pivot fixed
        E_v = pg.orbit_camera_extrinsic(E_h, dist, 0.0, 80.0)
        c_v = -E_v[:3, :3].T @ E_v[:3, 3]
        self.assertLess(float(c_v[2]), float(c_h[2]))
        self.assertAlmostEqual(float(E_v[0, 2]), 0.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(c_v + dist * E_v[2, :3])), 0.0, places=5)

    def test_detect_chassis_occlusion_mask_excludes_bottom_silhouette(self) -> None:
        from ipm_pipeline.ipm import detect_chassis_occlusion_mask

        h, w = 120, 160
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            paths = []
            for i in range(6):
                mask = np.zeros((h, w), dtype=np.uint8)
                # Driving road varies upper region, while stationary chassis occupies bottom-center
                mask[int(0.45 * h) : h, :] = 255
                mask[int(0.65 * h) : h, int(0.30 * w) : int(0.70 * w)] = 0
                p = td_path / f"{100 + i}_000000000.png"
                cv2.imwrite(str(p), mask)
                paths.append(p)

            valid = detect_chassis_occlusion_mask(paths, w, h, edge_dilate_px=5)
            self.assertIsNotNone(valid)
            assert valid is not None
            self.assertEqual(valid.shape, (h, w))
            # Stationary bottom chassis center is excluded; clear upper road remains valid
            self.assertFalse(bool(valid[h - 10, w // 2]))
            self.assertTrue(bool(valid[int(0.50 * h), w // 2]))

            # Masks without bottom silhouette return None
            clear_paths = []
            for i in range(6):
                full_road = np.full((h, w), 255, dtype=np.uint8)
                p = td_path / f"clear_{i}.png"
                cv2.imwrite(str(p), full_road)
                clear_paths.append(p)
            self.assertIsNone(detect_chassis_occlusion_mask(clear_paths, w, h))

    def test_normal_plane_raycast_matches_sloped_lidar_plane(self) -> None:
        from ipm_pipeline.geometry import Transform3D
        from ipm_pipeline.ipm import project_frame_ipm
        from ipm_pipeline.types import CameraConfig, CameraExtrinsics, CameraIntrinsics

        h_cam = 0.50
        intr = CameraIntrinsics(width=640, height=480, fx=400.0, fy=400.0, cx=320.0, cy=240.0)
        ext = CameraExtrinsics.from_transforms(
            T_base_cam=Transform3D(np.eye(3, dtype=np.float64), np.array([0.5, 0.0, h_cam], dtype=np.float64)),
            T_base_gps=Transform3D(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
            height_above_ground=h_cam,
            frame_convention="ros",
        )
        cfg = CameraConfig(name="test_cam", intrinsics=intr, extrinsics=ext)
        a_g, b_g, c_g = 0.06, -0.03, -0.45
        cam_b = np.array([0.5, 0.0, h_cam], dtype=np.float64)

        u, v, we, wn, weights, valid = project_frame_ipm(
            cam_e=0.0,
            cam_n=0.0,
            yaw=0.0,
            roll=0.0,
            pitch=0.0,
            cfg=cfg,
            res=0.25,
            fwd_min=2.0,
            fwd_max=6.0,
            lat_half=2.0,
            max_gsd_m=0.5,
            ground_plane_abc=(a_g, b_g, c_g),
            cam_in_base=cam_b,
        )
        self.assertTrue(np.any(valid))
        r_idx, c_idx = np.nonzero(valid)
        r0, c0 = int(r_idx[len(r_idx) // 2]), int(c_idx[len(c_idx) // 2])
        dx, dy = float(we[r0, c0]), float(wn[r0, c0])
        dz_expected = a_g * (cam_b[0] + dx) + b_g * (cam_b[1] + dy) + c_g - cam_b[2]

        r_opt_world = ext.effective_r_base_opt().T
        p_opt = r_opt_world @ np.array([dx, dy, dz_expected], dtype=np.float64)
        u_exp = intr.fx * (p_opt[0] / p_opt[2]) + intr.cx
        v_exp = intr.fy * (p_opt[1] / p_opt[2]) + intr.cy
        self.assertAlmostEqual(float(u[r0, c0]), float(u_exp), places=3)
        self.assertAlmostEqual(float(v[r0, c0]), float(v_exp), places=3)
        self.assertGreater(float(weights[r0, c0]), 0.0)

    def test_motion_weight_and_unseen_bridge_respect_non_road(self) -> None:
        from ipm_pipeline.ipm import compute_motion_frame_weight, stylize_green_black

        # Stationary duplicate pose is strongly downweighted; moving >=0.5m keeps full weight 1.0
        p0 = (10.0, 20.0, 0.2, 0.0, 0.0)
        self.assertEqual(compute_motion_frame_weight(p0, None), 1.0)
        self.assertAlmostEqual(compute_motion_frame_weight(p0, p0), 0.05, places=6)
        self.assertAlmostEqual(compute_motion_frame_weight((10.6, 20.0, 0.2, 0.0, 0.0), p0), 1.0, places=6)

        # Two large road halves separated by a narrow unseen wedge (seen==0)
        # while a flanking sidewalk stripe is observed non-road (seen>0, prob=0).
        res = 0.05
        prob = np.zeros((140, 240), dtype=np.float32)
        seen = np.zeros((140, 240), dtype=np.float32)
        prob[30:110, 20:105] = 0.95
        seen[30:110, 20:105] = 2.0
        prob[30:110, 120:205] = 0.95
        seen[30:110, 120:205] = 2.0  # 15 px = 0.75 m unseen gap (< bridge_unseen_m=1.6 m)
        # Observed non-road sidewalk directly above/below road (must never spill into)
        prob[10:30, 20:205] = 0.0
        seen[10:30, 20:205] = 2.0

        bridged = stylize_green_black(
            prob,
            seen,
            prob_threshold=0.5,
            close_m=0.0,
            padding_px=0,
            resolution_m=res,
            bridge_unseen_m=1.6,
            trim_thin_m=0.0,
        )
        g_mask = (bridged[:, :, 1] > 100).astype(np.uint8)
        num_cc, _ = cv2.connectedComponents(g_mask)
        self.assertEqual(num_cc - 1, 1)
        self.assertGreater(int(g_mask[65, 112]), 0)
        self.assertEqual(int(g_mask[20, 112]), 0)

    def test_play_gocart_csf_ransac_ground_overlay_and_z_surface(self) -> None:
        import open3d as o3d
        import play_gocart_in_lidar as pg
        from ipm_pipeline.lidar import segment_ground_ransac_csf

        # Sloped road ground (z = 0.04 * x) plus an overhanging/elevated obstacle directly inside road XY
        rx, ry = np.meshgrid(np.linspace(0.0, 20.0, 41), np.linspace(-3.0, 3.0, 13))
        rx, ry = rx.ravel(), ry.ravel()
        rz = 0.04 * rx
        wx = np.linspace(4.0, 16.0, 25)
        wy = np.full_like(wx, 0.5)
        wz = 0.04 * wx + 0.45  # curb / obstacle block inside road bounds
        xyz = np.vstack([np.column_stack([rx, ry, rz]), np.column_stack([wx, wy, wz])]).astype(np.float64)

        is_ground, z_ref, _ = segment_ground_ransac_csf(xyz, cloth_resolution=0.5, ransac_distance=0.06)
        n_ground_pts = len(rx)
        self.assertTrue(np.all(is_ground[:n_ground_pts]))
        self.assertFalse(np.any(is_ground[n_ground_pts:]))

        poses_xyz = np.column_stack([np.linspace(0.0, 20.0, 11), np.zeros(11), 0.04 * np.linspace(0.0, 20.0, 11)])
        blue_colors = pg._blue_height_colormap(xyz[:, 2])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            map_img = np.zeros((160, 400, 3), dtype=np.uint8)
            map_img[40:120, 40:360] = (94, 197, 34)  # green road covering y in [-2, 2], x in [1, 17]
            map_p = td_path / "ipm.png"
            meta_p = td_path / "ipm_meta.json"
            cv2.imwrite(str(map_p), map_img)
            meta_p.write_text(json.dumps({"east_min_m": -1.0, "north_max_m": 4.0, "resolution_m_per_px": 0.05}), encoding="utf-8")

            ov = pg._StaticIPMOverlay(
                map_p,
                meta_p,
                xyz,
                poses_xyz,
                blue_colors,
                is_ground=is_ground,
                z_ground_ref=z_ref,
            )
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            sheet = o3d.geometry.PointCloud()
            outline = o3d.geometry.LineSet()
            ov.update_3d_scene(pcd, sheet, outline, True)
            cols = np.asarray(pcd.colors)

            in_green_road = (np.abs(xyz[:n_ground_pts, 1]) <= 1.8) & (xyz[:n_ground_pts, 0] >= 1.2) & (xyz[:n_ground_pts, 0] <= 16.8)
            self.assertTrue(np.allclose(cols[:n_ground_pts][in_green_road], pg.LIGHT_GREEN_RGB, atol=1e-4))
            # Elevated points inside road XY stay blue (not turned green)
            self.assertTrue(np.allclose(cols[n_ground_pts:], blue_colors[n_ground_pts:], atol=1e-4))
            # 3D sheet Z hugs sloped ground plane (~0.04 * x - 0.025)
            sheet_pts = np.asarray(sheet.points)
            self.assertGreater(len(sheet_pts), 50)
            self.assertLess(float(np.max(np.abs(sheet_pts[:, 2] - (0.04 * sheet_pts[:, 0] - 0.025)))), 0.06)

    def test_play_gocart_topdown_path_map_rendering(self) -> None:
        import play_gocart_in_lidar as pg

        xs = np.linspace(0.0, 20.0, 41)
        poses_ts = np.linspace(100.0, 110.0, 41)
        poses_xyz = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
        px, py = np.meshgrid(np.linspace(-2.0, 22.0, 30), np.linspace(-4.0, 4.0, 10))
        pcd_xyz = np.column_stack([px.ravel(), py.ravel(), np.zeros(px.size)]).astype(np.float64)
        blue_colors = pg._blue_height_colormap(pcd_xyz[:, 2])

        ov = pg._PathTopdownOverlay(pcd_xyz, poses_xyz, poses_ts, blue_colors, resolution=0.10)
        early = ov.render_2d_overlay(None, poses_xyz[4], 0.0, poses_ts[4], poses_ts[0])
        late = ov.render_2d_overlay(None, poses_xyz[36], 0.0, poses_ts[36], poses_ts[0])
        hi_res = ov.render_highres_path_map(None, poses_ts[36], poses_ts[0])

        self.assertGreater(early.shape[0], 50)
        self.assertEqual(early.shape, late.shape)
        self.assertGreater(int(np.count_nonzero(np.any(early != late, axis=2))), 20)
        # Yellow driven trail pixels appear near midpoint (x=10) only once playback passes it
        mid_c = int(round(((10.0 - ov.e_min) / ov.resolution - ov.bg_c0) * ov.disp_scale))
        mid_r = int(round(((ov.n_max - 0.0) / ov.resolution - ov.bg_r0) * ov.disp_scale))
        self.assertGreater(int(late[mid_r, mid_c, 2]), int(early[mid_r, mid_c, 2]) + 50)
        self.assertGreater(hi_res.shape[1], 100)

    def test_play_gocart_presegmented_pcd_sequential_highlight(self) -> None:
        import open3d as o3d
        import play_gocart_in_lidar as pg

        # Straight 40m road with pre-segmented green ground labels (y in [-2,2]) + unsegmented blue walls/curb (y > 3)
        rx, ry = np.meshgrid(np.linspace(0.0, 40.0, 81), np.linspace(-4.0, 4.0, 17))
        xyz = np.column_stack([rx.ravel(), ry.ravel(), np.where(np.abs(ry.ravel()) > 2.5, 0.8, 0.0)]).astype(np.float64)
        labels = np.where(np.abs(xyz[:, 1]) <= 2.2, 1, 0).astype(np.uint32)
        poses_ts = np.linspace(100.0, 120.0, 41)
        poses_xyz = np.column_stack([np.linspace(0.0, 40.0, 41), np.zeros(41), np.zeros(41)])
        poses_yaws = np.zeros(41, dtype=np.float64)
        blue_colors = pg._blue_height_colormap(xyz[:, 2])

        ov = pg._SegmentedPCDProgressOverlay(
            xyz,
            labels,
            poses_xyz,
            poses_yaws,
            poses_ts,
            blue_colors,
            resolution=0.12,
            reveal_ahead=8.0,
            reveal_behind=2.0,
            reveal_lat=5.0,
        )
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        sheet = o3d.geometry.PointCloud()
        outline = o3d.geometry.LineSet()

        # At t=t0 (x=0): near front ground (x<=8) is green; far end (x>=25) stays blue
        ov.sync_to_time(float(poses_ts[0]))
        ov.update_3d_scene(pcd, sheet, outline, True)
        cols0 = np.asarray(pcd.colors)
        near = (labels == 1) & (xyz[:, 0] <= 7.5)
        far = (labels == 1) & (xyz[:, 0] >= 25.0)
        off_road = labels == 0
        self.assertTrue(np.allclose(cols0[near], pg.LIGHT_GREEN_RGB, atol=1e-4))
        self.assertTrue(np.allclose(cols0[far], blue_colors[far], atol=1e-4))
        self.assertTrue(np.allclose(cols0[off_road], blue_colors[off_road], atol=1e-4))

        # At t=t_end (x=40): all pre-segmented green ground points are lit green, off-road remains blue
        ov.sync_to_time(float(poses_ts[-1]))
        ov.update_3d_scene(pcd, sheet, outline, True)
        cols_end = np.asarray(pcd.colors)
        self.assertTrue(np.allclose(cols_end[labels == 1], pg.LIGHT_GREEN_RGB, atol=1e-4))
        self.assertTrue(np.allclose(cols_end[off_road], blue_colors[off_road], atol=1e-4))

        # Rewind back to t0 cleanly un-highlights far points back to blue
        ov.sync_to_time(float(poses_ts[0]))
        ov.update_3d_scene(pcd, sheet, outline, True)
        cols_rewound = np.asarray(pcd.colors)
        self.assertTrue(np.allclose(cols_rewound[far], blue_colors[far], atol=1e-4))

    def test_play_gocart_camera_and_panel_helpers(self) -> None:
        import play_gocart_in_lidar as pg

        eye = np.array([0.0, -10.0, 5.0], dtype=np.float64)
        center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        fwd = center - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        dist = float(np.linalg.norm(center - eye))

        eye_o, cen_o, up_o = pg.orbit_lookat_pose(eye, center, up, dx=40.0, dy=-25.0)
        self.assertTrue(np.allclose(cen_o, center, atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.norm(cen_o - eye_o)), dist, places=5)
        self.assertGreater(float(np.linalg.norm(eye_o - eye)), 0.1)
        self.assertAlmostEqual(float(np.linalg.norm(up_o)), 1.0, places=5)

        eye_p, cen_p = pg.pan_lookat_pose(eye, center, up, dx=30.0, dy=-20.0, dist=dist)
        shift_eye = eye_p - eye
        shift_cen = cen_p - center
        self.assertTrue(np.allclose(shift_eye, shift_cen, atol=1e-9))
        self.assertAlmostEqual(float(np.dot(shift_cen, fwd)), 0.0, places=6)

        up_r = pg.roll_lookat_pose(eye, center, up, theta=0.45)
        self.assertAlmostEqual(float(np.linalg.norm(up_r)), 1.0, places=6)
        self.assertAlmostEqual(float(np.dot(up_r, fwd)), 0.0, places=6)
        self.assertAlmostEqual(float(np.dot(up_r, up)), np.cos(0.45), places=5)

        # Wide landscape image in BGR: B=20, G=180, R=240 -> RGB must swap B & R and letterbox centered
        bgr = np.zeros((100, 200, 3), dtype=np.uint8)
        bgr[:, :, 0] = 20
        bgr[:, :, 1] = 180
        bgr[:, :, 2] = 240
        rgb_panel = pg.fit_bgr_into_panel(bgr, panel_w=200, panel_h=200, bg_bgr=(10, 10, 10))
        self.assertEqual(rgb_panel.shape, (200, 200, 3))
        self.assertTrue(rgb_panel.flags["C_CONTIGUOUS"])
        # Top padding bar is background (10, 10, 10); center pixel has swapped (240, 180, 20)
        self.assertTrue(np.array_equal(rgb_panel[5, 100], np.array([10, 10, 10], dtype=np.uint8)))
        self.assertTrue(np.array_equal(rgb_panel[100, 100], np.array([240, 180, 20], dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
