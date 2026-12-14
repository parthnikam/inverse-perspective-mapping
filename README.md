# Top-Down Road Mapping & LiDAR Segmentation

Turns camera road masks, GPS, IMU, and LiDAR scans into:
1. A top-down green-on-black road map (`ipm_road_map_green.png`).
2. A top-down LiDAR map with the road map overlaid on top (`lidar_topdown_map.png`, `lidar_ipm_overlay.png`).
3. A stitched 3D LiDAR point cloud with drivable road points labeled (`segmented_stitched_lidar.pcd`).

---

## Files and What They Do

### Runnable Scripts
- `run_full_pipeline.py` — Runs the full workflow in one go: builds the top-down road map from camera masks, builds the top-down LiDAR map, and creates the overlay image.
- `build_campus_ipm_map.py` — Builds only the top-down green-on-black road map (`ipm_road_map_green.png` + metadata JSON) from camera masks, GPS, and IMU.
- `lidar_topdown_overlay.py` — Builds the top-down LiDAR map and overlays an existing road map onto it.
- `segment_lidar_ground_plane.py` — Labels LiDAR ground points that fall inside the road map and stitches all scans into a single `.pcd` or `.ply` 3D point cloud.

### Library (`ipm_pipeline/`)
- `ipm_pipeline/pipelines.py` — High-level functions that connect file loading to the mapping and segmentation steps.
- `ipm_pipeline/ipm.py` — Projects camera road masks onto the ground grid and renders the green-on-black map.
- `ipm_pipeline/fusion.py` — Combines GPS positions and IMU readings into a smooth vehicle path.
- `ipm_pipeline/lidar.py` — Transforms LiDAR scans, fits the local ground height, renders top-down maps, and downsamples point clouds.
- `ipm_pipeline/geometry.py` — 3D rotation and coordinate transform helpers.
- `ipm_pipeline/cli.py` — Shared command-line flags used by the 4 scripts.
- `ipm_pipeline/types.py` — Data structures for camera settings, sensor mounts, and map grids.
- `ipm_pipeline/io/` — File readers and writers:
  - `urdf.py` — Reads sensor positions and orientations from a `.urdf` file.
  - `tf.py` — Reads legacy `tf.csv` / `tf_static.csv` transform files.
  - `calibration.py` — Reads camera intrinsics (`fx`, `fy`, `cx`, `cy`) from YAML/JSON files.
  - `datasets.py` — Loads GPS/IMU CSVs, parses timestamps from filenames, and reads/writes images and JSON.
  - `pointcloud.py` — Reads `.pcd` scans and writes stitched `.pcd` or `.ply` point clouds.
- `tests/test_pipeline.py` — Automated unit and end-to-end tests.

---

## Expected Input Folders

Inside `--data-dir`:
- `gps/data.csv` (or `gps/gps.csv`) — columns: `timestamp_ns`, `latitude`, `longitude`, `altitude`
- `imu/data.csv` (or `imu/imu.csv`) — columns: `timestamp_ns`, `angular_velocity_{x,y,z}` (or `angular_z`), `linear_acceleration_{x,y,z}`, `orientation_{x,y,z,w}`
- `lidar/*.pcd` — timestamped LiDAR scans (binary or ASCII `.pcd`)
- `camera_info/` (optional) — camera intrinsics YAML/JSON files (e.g. `zed_left/camera_info.yaml`, `zed_right/camera_info.yaml`, or `intrinsics_vggt.json`)

Outside `--data-dir`:
- `--left-masks` / `--right-masks` — folders of timestamped road mask images (`*.png` / `*.jpg`, white = road, black = non-road). Use `--camera NAME=DIR` for additional cameras.
- `--urdf` — rover `.urdf` file describing where GPS, IMU, LiDAR, and cameras are mounted (or `--tf-dir` for legacy TF CSVs).

---

## Commands

### 1. Full Pipeline (Road Map + LiDAR Map + Overlay)
```bash
python3 run_full_pipeline.py \
  --data-dir /path/to/dataset \
  --left-masks /path/to/left_masks \
  --right-masks /path/to/right_masks \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```
If your left and right cameras sit on either side of a shared camera link (e.g. 12 cm apart), add `--stereo-baseline 0.12`.

### 2. Road Map Only
```bash
python3 build_campus_ipm_map.py \
  --data-dir /path/to/dataset \
  --left-masks /path/to/left_masks \
  --right-masks /path/to/right_masks \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```

### 3. LiDAR Top-Down Map + Overlay
Uses the road map already saved in `--output-dir`:
```bash
python3 lidar_topdown_overlay.py \
  --data-dir /path/to/dataset \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output
```

### 4. Segment & Stitch 3D LiDAR Point Cloud
Uses the road map in `--output-dir` to label drivable ground points and stitch scans into one file:
```bash
python3 segment_lidar_ground_plane.py \
  --data-dir /path/to/dataset \
  --urdf /path/to/rover.urdf \
  --output-dir /path/to/output \
  --voxel-size 0.05
```

---

## Parameters and What They Mean

### Input / Output Paths
| Flag | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | required | Dataset folder containing `gps/`, `imu/`, and `lidar/`. |
| `--output-dir` | required | Folder where output images, metadata JSONs, and point clouds are saved. |
| `--left-masks` | optional | Folder of road mask images for the left camera. |
| `--right-masks` | optional | Folder of road mask images for the right camera. |
| `--camera NAME=DIR` | optional | Extra camera mask folder (can be passed multiple times). |
| `--urdf` | required* | Path to rover `.urdf` file (*or use `--tf-dir` instead). |
| `--tf-dir` | optional | Folder with legacy `tf.csv` and `tf_static.csv` (alternative to `--urdf`). |
| `--lidar-dir` | `<data-dir>/lidar` | Custom folder for `.pcd` scans. |
| `--output-name` | `ipm_road_map_green.png` | Output filename for the green road map (`run_full_pipeline.py`, `build_campus_ipm_map.py`). |
| `--debug-dir` | off | Folder to save debug images (`ipm_prob.png` and `ipm_green_with_track.png`). |
| `--skip-lidar` | off | Only build the green road map and skip LiDAR processing (`run_full_pipeline.py`). |

### Camera & Sensor Mount Settings
| Flag | Default | Meaning |
| --- | --- | --- |
| `--camera-link` | auto-detect | Name of the camera link in the URDF (if auto-detection picks the wrong one). |
| `--stereo-baseline` | `0.0` | Distance in meters between left (`+b/2`) and right (`-b/2`) cameras on a shared link. |
| `--cam-convention` | auto | Axis layout of the camera link (`ros`, `optical`, or `x_fwd_y_right_z_down`). |
| `--camera-info-dir` | `<data-dir>/camera_info` | Folder containing camera intrinsics files. |
| `--left-camera-info`, `--right-camera-info` | auto | Specific intrinsics YAML/JSON file for the left or right camera. |
| `--fx`, `--fy`, `--cx`, `--cy` | auto | Shared camera focal length and optical center overrides (pixels). |
| `--left-fx/fy/cx/cy`, `--right-fx/fy/cx/cy` | auto | Per-camera focal length and optical center overrides (pixels). |
| `--base-height` | auto | Height of `base_link` above ground in meters (used if not defined in URDF). |
| `--cam-height` | from LiDAR/URDF | Override camera height above ground in meters (auto-refined from LiDAR when available). |
| `--no-lidar-height` | off | Keep URDF camera height instead of refining it from LiDAR ground height. |
| `--cam-pitch`, `--cam-yaw`, `--cam-roll` | `0.0` | Extra camera angle adjustments in degrees (pitch down, yaw left, roll). |
| `--no-dyn-attitude` | off | Turn off IMU tilt (roll/pitch) stabilization. |

### Road Map Projection Settings
| Flag | Default | Meaning |
| --- | --- | --- |
| `--resolution` | `0.05` | Map pixel size in meters (e.g. `0.05` = 5 cm per pixel). |
| `--fwd-min`, `--fwd-max` | `1.8`, `13.5` | Closest and farthest forward distance from the camera to project onto the map (meters). |
| `--lat` | `11.0` | Side-to-side half-width of the projected area per frame (meters). |
| `--prob-threshold` | `0.50` | Minimum weighted road score (`0` to `1`) for a cell to count as road. |
| `--min-mask-frac` | `0.12` | Skip frames where less than this fraction of the mask is road (filters blank/bad masks). |
| `--close-m` | `0.25` | Size in meters of the small gap-filling filter applied to the final road mask. |
| `--edge-sigma` | `0.0` | Optional edge blur in pixels (`0.0` keeps crisp road edges). |
| `--max-gsd` | `0.25` | Maximum ground meters per camera pixel allowed (`0` disables); cuts off far grazing rays that cause spikes. |
| `--max-frames` | all | Maximum number of mask frames to process per camera. |

### LiDAR & 3D Segmentation Settings
| Flag | Default | Meaning |
| --- | --- | --- |
| `--lidar-resolution` | `0.05` | Top-down LiDAR image pixel size in meters. |
| `--min-range`, `--max-range` | `1.5`, `35.0` | Ignore LiDAR points closer than `min-range` or farther than `max-range` (meters). |
| `--stride` | `1` | Process every N-th LiDAR scan (e.g. `2` skips every other scan for faster runs). |
| `--max-scans` | all | Maximum number of LiDAR scans to process. |
| `--ipm-map` | `<output-dir>/ipm_road_map_green.png` | Road map image to overlay or use for segmentation. |
| `--ipm-meta` | `<output-dir>/ipm_road_map_metadata.json` | Metadata JSON matching `--ipm-map`. |
| `--output` | `<output-dir>/segmented_stitched_lidar.pcd` | Output path for the stitched 3D point cloud (`.pcd` or `.ply`). |
| `--raw-ground-output` | `<output-dir>/ground_plane_raw.pcd` | Output path for segmented ground-plane points before outlier removal. |
| `--ground-only-output` | `<output-dir>/ground_plane_cleaned.pcd` | Output path for segmented ground-plane points after Statistical Outlier Removal (SOR). |
| `--save-per-scan-dir` | off | Optional folder to save each segmented scan individually. |
| `--z-min`, `--z-max` | `-0.5`, none | Keep LiDAR points within this height range relative to the local ground (`--z-max` defaults to no limit so full building heights are kept). |
| `--ground-z-min`, `--ground-z-max` (`--max-ground-height`) | `-0.5`, `0.12` | Height band around the local ground counted as ground plane (ignores sidewalks and buildings above `ground-z-max`). |
| `--sor-mean-k` | `50` | Number of neighbors used by Statistical Outlier Removal (SOR) on ground-plane points. |
| `--sor-std-mul` | `1.0` | Standard deviation threshold multiplier for Statistical Outlier Removal. |
| `--no-sor` | off | Skip Statistical Outlier Removal on ground-plane points. |
| `--road-alpha-threshold` | `0.5` | Green brightness cutoff (`0` to `1`) on the road map to count as drivable road. |
| `--ground-label` | `1` | Integer label written to drivable road points (`0` is non-road). |
| `--voxel-size` | `0.0` | Downsample voxel size in meters for the stitched cloud (`0` keeps all points). |

---

## Output Files

Saved inside `--output-dir`:
- `ipm_road_map_green.png` — Top-down green road map on a black background.
- `ipm_road_map_metadata.json` — Map bounds, resolution, camera stats, and origin coordinates.
- `lidar_topdown_map.png` — Top-down LiDAR intensity/height map.
- `lidar_ipm_overlay.png` — LiDAR map with the green road map overlaid on top.
- `lidar_topdown_metadata.json` — LiDAR map bounds, scan counts, and resolution.
- `ground_plane_raw.pcd` — Segmented ground-plane points before Statistical Outlier Removal.
- `ground_plane_cleaned.pcd` — Ground-plane points after Statistical Outlier Removal.
- `segmented_stitched_lidar.pcd` — Combined 3D point cloud containing full-height buildings/objects plus the cleaned ground-plane points.
- `segmented_stitched_lidar_metadata.json` — Point counts and settings used for the stitched cloud.

---

## Requirements & Tests

- Python 3.10+
- `numpy`
- `opencv-python` (`cv2`)
- `scipy` (for fast Statistical Outlier Removal; falls back to `pcl_outlier_removal` from `pcl-tools` if unavailable)

Run the test suite:
```bash
python3 -m unittest tests/test_pipeline.py
```
