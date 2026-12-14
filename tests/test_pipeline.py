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
    FusedTrajectory,
    GPSData,
    IMUData,
    URDFTree,
    build_camera_config,
    build_sensor_rig_from_urdf,
    clean_road_map_uniform_width,
    load_pcd_xyzi,
    resolve_camera_intrinsics,
    rot_z,
    uniform_width_road_mask,
    zhang_suen_thinning,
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
            cleaned_png = out_dir / "cleaned_map.png"
            ipm_meta = out_dir / "ipm_road_map_metadata.json"
            lidar_png = out_dir / "lidar_topdown_map.png"
            overlay_png = out_dir / "lidar_ipm_overlay.png"
            lidar_meta = out_dir / "lidar_topdown_metadata.json"
            for p in (ipm_png, cleaned_png, ipm_meta, lidar_png, overlay_png, lidar_meta, out_dir / "debug" / "ipm_green_with_track.png"):
                self.assertTrue(p.is_file(), f"Missing expected output: {p}")

            self.assertEqual(cv2.imread(str(cleaned_png)).shape, cv2.imread(str(ipm_png)).shape)

            meta = json.loads(ipm_meta.read_text(encoding="utf-8"))
            self.assertEqual(Path(meta["cleaned_map"]), cleaned_png)
            self.assertGreater(meta["average_road_width_m"], 0.0)
            self.assertGreater(meta["average_road_width_px"], 0.0)
            self.assertIn("left", meta["cameras"])
            self.assertIn("right", meta["cameras"])
            self.assertGreater(meta["cameras"]["left"]["frames_used"], 0)
            self.assertGreater(meta["cameras"]["right"]["frames_used"], 0)

            stitched_pcd = out_dir / "segmented_stitched_lidar.pcd"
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
            self.assertTrue(stitched_pcd.is_file())
            pts = load_pcd_xyzi(stitched_pcd)
            self.assertGreater(len(pts), 50)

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
            self.assertTrue((standalone_out / "cleaned_map.png").is_file())

            l_res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "lidar_topdown_overlay.py"),
                    "--data-dir", str(data_dir),
                    "--urdf", str(urdf_path),
                    "--output-dir", str(standalone_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(l_res.returncode, 0, msg=l_res.stdout + "\n" + l_res.stderr)
            self.assertTrue((standalone_out / "lidar_ipm_overlay.png").is_file())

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

    def test_clean_road_map_uniform_width(self) -> None:
        mask = np.zeros((300, 400), dtype=np.uint8)
        for t in np.linspace(0.0, 1.0, 250):
            x = int(50 + 300 * t)
            y = int(150 + 40 * math.sin(2.0 * math.pi * t))
            r = int(15 + 10 * math.sin(3.0 * math.pi * t))
            cv2.circle(mask, (x, y), r, 255, -1)

        uniform_mask, avg_w = uniform_width_road_mask(mask)
        self.assertGreater(avg_w, 20.0)
        self.assertLess(avg_w, 45.0)
        skel_out = zhang_suen_thinning(uniform_mask)
        dist_out = cv2.distanceTransform((uniform_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        widths_out = 2.0 * dist_out[skel_out > 0]
        self.assertAlmostEqual(float(widths_out.mean()), avg_w, delta=2.0)
        self.assertLess(float(widths_out.std()), 2.5)

        green_bgr = np.zeros((300, 400, 3), dtype=np.uint8)
        green_bgr[mask > 0] = (94, 197, 34)
        cleaned_bgr, avg_w_bgr = clean_road_map_uniform_width(green_bgr, edge_sigma_px=0.0)
        self.assertEqual(cleaned_bgr.shape, green_bgr.shape)
        self.assertAlmostEqual(avg_w_bgr, avg_w, delta=0.5)


if __name__ == "__main__":
    unittest.main()
