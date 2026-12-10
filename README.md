# GPS + IMU Backed IPM & LiDAR Top-Down Mapping

Generates a georeferenced, video-game-style green-on-black drivable road map from timestamped camera masks, GPS, and IMU data via Inverse Perspective Mapping (IPM), builds an aligned top-down LiDAR map in the same ENU frame, and overlays the road map onto the LiDAR point cloud.

## Repository Layout

```
ipm/
├── run_full_pipeline.py       # Unified end-to-end CLI (IPM map + LiDAR map + overlay)
├── build_campus_ipm_map.py    # Standalone CLI for green-on-black IPM road map
├── lidar_topdown_overlay.py   # Standalone CLI for LiDAR top-down map + IPM overlay
├── ipm_pipeline/              # Reusable core library
│   ├── __init__.py
│   ├── calibration.py         # Camera intrinsics resolution, TF loading, rotations
│   ├── fusion.py              # WGS84->ENU GPS + 100 Hz IMU gyro/attitude fusion
│   ├── ipm_mapper.py          # Per-frame ray-ground IPM projection & green/black styling
│   └── lidar_mapper.py        # Binary/ASCII PCD aggregation, height rendering & overlay
├── legacy/                    # Archived earlier GoCart/draft scripts
└── README.md
```

## Expected Dataset Structure

Each dataset folder passed as `data_root` should follow this structure:

- `camera_mask/`: Timestamped road masks (`*.jpg` / `*.png`, e.g. `000001_1796885889052461412.jpg` or `YYYYMMDD_HHMMSS_microseconds.png`).
- `camera_info/`: `calibration.json` (ROS `K`, `width`, `height`) and/or `intrinsics_vggt.json`. If `K` is zero or missing, `calibration.py` falls back to `intrinsics_vggt.json` or a scaled 16:9 default (`1549.54, 1536.92` at `1920×1080`), which can be overridden via `--fx/--fy/--cx/--cy`.
- `gps/gps.csv`: Columns `timestamp_ns`, `latitude`, `longitude`, `altitude`.
- `imu/imu.csv`: Columns `timestamp_ns`, `angular_z`, `orientation_x`, `orientation_y`, `orientation_z`, `orientation_w`.
- `lidar/*.pcd`: Timestamped binary or ASCII PCD scans (`x y z intensity`).
- `tf/tf.csv` & `tf/tf_static.csv`: Sensor mount transforms (`base_link -> velodyne`, `velodyne -> gps_link`, `velodyne -> camera_link`).

## Quick Start

### 1. Run the Full Pipeline (Recommended)

Runs GPS+IMU fusion once, generates the green-on-black IPM road map, builds the LiDAR top-down map, and saves the aligned overlay:

```bash
python3 run_full_pipeline.py /path/to/dataset
```

To write outputs to a separate folder instead of inside the dataset folder:

```bash
python3 run_full_pipeline.py /path/to/dataset --output-dir ./out
```

### 2. Run Individual Stages

Generate only the green-on-black IPM road map:

```bash
python3 build_campus_ipm_map.py --data-root /path/to/dataset --debug-dir ./debug
```

Generate the LiDAR top-down map and overlay an existing IPM map:

```bash
python3 lidar_topdown_overlay.py --data-root /path/to/dataset
```

### Common Options

| Flag | Default | Description |
| --- | --- | --- |
| `--output-dir` | `data_root` | Directory where PNGs and metadata JSONs are saved |
| `--resolution` | `0.05` | IPM grid resolution in meters/pixel |
| `--lidar-resolution` | `0.05` | LiDAR grid resolution in meters/pixel |
| `--cam-height` | `0.72` | Camera height above ground plane in meters |
| `--cam-pitch`, `--cam-yaw` | `0.0` | Static camera pitch down / yaw left in degrees |
| `--fx`, `--fy`, `--cx`, `--cy` | auto | Override camera intrinsics in pixels |
| `--fwd-min`, `--fwd-max`, `--lat` | `1.8`, `13.5`, `11.0` | IPM ground projection bounds (meters) |
| `--prob-threshold` | `0.40` | Weighted road probability cutoff |
| `--min-mask-frac` | `0.12` | Skip blank/failed mask dropouts below this road ratio |
| `--close-m` | `2.0` | Elliptical morphological closing scale (meters) |
| `--no-dyn-attitude` | off | Disable IMU dynamic roll/pitch stabilization |
| `--stride`, `--max-range` | `1`, `35.0` | LiDAR scan stride and maximum range (meters) |
| `--skip-lidar` | off | Skip LiDAR top-down map & overlay in `run_full_pipeline.py` |

## Pipeline Details & Outputs

1. **GPS + IMU Fusion (`ipm_pipeline/fusion.py`)**:
   - Converts WGS84 `(lat, lon)` to local North-up / East-right **ENU** meters relative to the first GPS fix.
   - Calibrates IMU yaw frame offset and linear gyro Z bias against moving GPS course (`>= 0.65 m/s`), then applies a smooth low-frequency drift correction on top of 100 Hz gyro integration.
   - Extracts dynamic IMU roll/pitch deviations around the sequence median to stabilize bumps without biasing static mount pitch.
2. **IPM Road Mapping (`ipm_pipeline/ipm_mapper.py`)**:
   - Applies the `gps_link -> camera_link` lever arm from `tf_static.csv`.
   - Skips blank/failed mask frames (`< --min-mask-frac`) and accumulates distance-weighted (`1 / (1 + (f/5.5)^3)`) road probabilities via `cv2.remap`.
   - Produces **`ipm_road_map_green.png`** (`#22C55E` road on `#000000` background) and **`ipm_road_map_metadata.json`**.
3. **LiDAR Mapping & Overlay (`ipm_pipeline/lidar_mapper.py`)**:
   - Transforms each scan via `base_link -> velodyne` (`tf.csv`) and `gps_link` lever arm (`tf_static.csv`) into the shared ENU grid, normalizing height relative to local ground per scan.
   - Produces **`lidar_topdown_map.png`** (ground density/intensity in cool slate, elevated curbs/walls/trees/buildings in height-colored Turbo), **`lidar_ipm_overlay.png`** (georeferenced green IPM road blended over the LiDAR map with a boundary contour), and **`lidar_topdown_metadata.json`**.

## Requirements

- Python 3.10+
- `numpy`
- `opencv-python` (`cv2`)
