# GPS + IMU Backed Multi-Camera IPM & LiDAR Top-Down Mapping

Generates a georeferenced, video-game-style green-on-black drivable road map from timestamped multi-camera road masks (e.g. separate left and right cameras), GPS, IMU, and a rover `.urdf` via Inverse Perspective Mapping (IPM), builds an aligned top-down LiDAR map in the same ENU frame, overlays the road map onto the LiDAR point cloud, and optionally segments/stitches labeled 3D point clouds.

## Repository Layout

```
ipm/
├── run_full_pipeline.py          # Unified end-to-end CLI (IPM map + LiDAR map + overlay)
├── build_campus_ipm_map.py       # Standalone CLI for multi-camera green-on-black IPM road map
├── lidar_topdown_overlay.py      # Standalone CLI for LiDAR top-down map + IPM overlay
├── segment_lidar_ground_plane.py # Segment LiDAR ground plane overlapping IPM map & stitch .pcd/.ply
├── ipm_pipeline/                 # Modular core library (pure math separated from I/O)
│   ├── __init__.py               # Public package exports
│   ├── types.py                  # Core dataclasses & protocols (Transform3D, CameraConfig, SensorRig, ...)
│   ├── geometry.py               # Pure 3D rotations, SE(3) composition, quaternion/RPY conversions
│   ├── fusion.py                 # Pure WGS84->ENU + 100 Hz IMU gyro/attitude fusion
│   ├── ipm.py                    # Pure ray-ground IPM projection, multi-camera accumulator, styling
│   ├── lidar.py                  # Pure LiDAR transforms, ground plane fit, top-down render, overlay, voxel filter
│   ├── pipelines.py              # High-level orchestration gluing I/O adapters to core math
│   ├── cli.py                    # Shared CLI argument builders & assembly helpers
│   └── io/                       # Pluggable I/O adapters
│       ├── urdf.py               # URDF XML kinematic tree parser & SensorRig builder
│       ├── tf.py                 # Optional legacy ROS tf.csv / tf_static.csv loader
│       ├── calibration.py        # Per-camera intrinsics resolution (JSON / VGGT / CLI overrides)
│       ├── datasets.py           # GPS/IMU CSV loaders, filename timestamp parser, mask/image/JSON I/O
│       └── pointcloud.py         # Binary/ASCII .pcd reader & streaming .pcd/.ply writer
├── tests/                        # Unit & end-to-end pipeline tests
├── legacy/                       # Archived earlier GoCart/draft scripts
└── README.md
```

## Expected Inputs

All paths are passed explicitly on the CLI (no hardcoded default dataset paths):

- `--data-dir`: Parent dataset directory containing:
  - `gps/data.csv` (or `gps/gps.csv`) with `timestamp_ns`, `latitude`, `longitude`, `altitude` (and optional `status`)
  - `imu/data.csv` (or `imu/imu.csv`) with `timestamp_ns`, `angular_velocity_{x,y,z}` (or `angular_z`), `linear_acceleration_{x,y,z}`, `orientation_{x,y,z,w}`
  - `lidar/*.pcd` (timestamped binary or ASCII PCD scans)
  - Optional `camera_info/` or per-camera folders (`zed_left/camera_info.yaml`, `zed_right/camera_info.yaml`, `camera_info/calibration.json`, etc.)
- `--left-masks` / `--right-masks`: Separate directories containing timestamped road masks (`*.jpg` / `*.png`) for the left and right cameras (additional cameras can be passed via `--camera NAME=DIR`).
- `--urdf`: Path to the rover `.urdf` file defining sensor mounts relative to `base_link` (or `--tf-dir` for legacy `tf.csv`/`tf_static.csv`).
- `--output-dir`: Directory where generated PNGs, point clouds, and metadata JSONs are saved.

## Quick Start

### 1. Run the Full Pipeline

```bash
python3 run_full_pipeline.py \
  --data-dir /path/to/dataset \
  --left-masks /path/to/left_masks \
  --right-masks /path/to/right_masks \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```

The URDF automatically resolves `base_link`, `base_footprint`, `gps_link`, `imu_link`, `livox_frame` (LiDAR), and the shared camera base link (`zedxone_camera_link` / `camera_link`). If your left and right cameras are offset laterally on either side of that shared camera link, pass `--stereo-baseline` (in meters):

```bash
python3 run_full_pipeline.py \
  --data-dir /path/to/dataset \
  --left-masks /path/to/left_masks \
  --right-masks /path/to/right_masks \
  --urdf /path/to/rover.urdf \
  --stereo-baseline 0.12 \
  --output-dir /path/to/output
```

### 2. Run Individual Stages

IPM road map only:

```bash
python3 build_campus_ipm_map.py \
  --data-dir /path/to/dataset \
  --left-masks /path/to/left_masks \
  --right-masks /path/to/right_masks \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```

LiDAR top-down map + IPM overlay (using previously generated IPM map in `--output-dir`):

```bash
python3 lidar_topdown_overlay.py \
  --data-dir /path/to/dataset \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```

Segment & stitch 3D LiDAR point clouds using the aligned IPM map:

```bash
python3 segment_lidar_ground_plane.py \
  --data-dir /path/to/dataset \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output \
  --voxel-size 0.05
```

## Common Options

| Flag | Default | Description |
| --- | --- | --- |
| `--left-masks`, `--right-masks` | required (at least 1) | Left and right camera mask directories (`--camera NAME=DIR` for more) |
| `--urdf` | required (or `--tf-dir`) | Rover `.urdf` defining sensor transforms (`livox_frame`, shared camera link, etc.) |
| `--camera-link` | auto-detect | Optional override for the shared URDF camera base link |
| `--stereo-baseline` | `0.0` | Optional lateral separation (m) placing left (`+b/2`) and right (`-b/2`) on the camera link |
| `--cam-convention` | auto (`optical` if `"optical"` in link name, else `ros`) | Camera axis convention (`ros`, `optical`, `x_fwd_y_right_z_down`) |
| `--left-camera-info`, `--right-camera-info` | auto | Per-camera intrinsics YAML/JSON files (e.g. `zed_left/camera_info.yaml`) |
| `--left-fx/--left-fy/--left-cx/--left-cy` | auto | Per-camera intrinsics overrides (same for `--right-*` or shared `--fx`...) |
| `--base-height` | auto (`base_footprint` if present) | Height of `base_link` above ground (m); camera heights follow from URDF Z |
| `--cam-height` | URDF-derived or `0.72` | Explicit override for camera height above ground (m) |
| `--resolution`, `--lidar-resolution` | `0.05` | ENU grid resolution in meters/pixel |
| `--fwd-min`, `--fwd-max`, `--lat` | `1.8`, `13.5`, `11.0` | IPM ground projection bounds (meters) |
| `--prob-threshold` | `0.40` | Weighted road probability cutoff |
| `--min-mask-frac` | `0.12` | Skip blank/failed masks below this road ratio |
| `--close-m` | `2.0` | Elliptical morphological closing scale (meters) |
| `--no-dyn-attitude` | off | Disable IMU dynamic roll/pitch stabilization |
| `--stride`, `--max-range` | `1`, `35.0` | LiDAR scan stride and maximum range (meters) |
| `--skip-lidar` | off | Skip LiDAR top-down map & overlay in `run_full_pipeline.py` |

## Requirements

- Python 3.10+
- `numpy`
- `opencv-python` (`cv2`)
