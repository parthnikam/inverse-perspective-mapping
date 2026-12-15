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
- `lidar_topdown_overlay.py` — Overlays an existing green IPM road map onto a single `.pcd` file, finds intersecting ground points via RANSAC + Inverted Cloth Simulation, and saves a green/blue colored `.pcd` + top-down PNGs.
- `play_gocart_in_lidar.py` — Unified desktop player displaying the 3D LiDAR ground playback in the main canvas, stacked Left/Right camera overlay frames on the top-right, the live top-down road/path map on the bottom-right, `pcl_viewer`-style controls, and continuous looping by default.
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

### 3. LiDAR Overlay + Ground Intersection on a Single `.pcd`
Uses `--pcd` (e.g. from `clean_lidar_data.py` or a stitched scan) and overlays the road map already saved in `--output-dir`, coloring intersecting ground points green and everything else blue:
```bash
python3 lidar_topdown_overlay.py \
  --pcd /path/to/cleaned_cloud.pcd \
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

### 5. Play Go-Kart Sequentially Inside Segmented Map
Pass the pre-segmented `lidar_ipm_overlay.pcd` from step 3 along with `--left-masks` and `--right-masks` (e.g. `image_overlays`) to launch the unified dashboard (3D view center, stacked left/right overlays top-right, top-down map bottom-right, continuous looping enabled):
```bash
python3 play_gocart_in_lidar.py \
  --data-dir /path/to/dataset \
  --pcd /path/to/output/lidar_ipm_overlay.pcd \
  --left-masks /path/to/left_image_overlays \
  --right-masks /path/to/right_image_overlays \
  --urdf /path/to/rover.urdf \
  --follow
```
Mouse & Keyboard Controls (`pcl_viewer` style):
- `Left-drag`: Orbit | `Shift + Left-drag` or `Middle-drag`: Pan | `Ctrl + Left-drag`: Roll | `Scroll` or `Right-drag Up/Down`: Zoom
- `Space`/`P`: Play/Pause | `F`: Follow | `T`: Top-Down | `M`: Road Outline | `R`: Restart | `C`: Reset Camera | `[`/`]`: ±1s | `Q`/`Esc`: Quit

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
| `--cam-height` | from URDF (or `0.72`) | Override camera height above ground in meters. |
| `--cam-pitch`, `--cam-yaw`, `--cam-roll` | `0.0` | Extra camera angle adjustments in degrees (pitch down, yaw left, roll). |
| `--no-dyn-attitude` | off | Turn off IMU tilt (roll/pitch) stabilization. |
| `--no-lidar-height` | off | Skip automatic camera height estimation from LiDAR ground scans. |
| `--no-extrinsic-calib` | off | Skip automatic per-camera `yaw`/`pitch`/`roll` calibration against LiDAR edges. |
| `--no-lidar-normal` | off | Project onto a flat horizontal plane instead of local LiDAR normal ground planes. |

### Road Map Projection Settings
| Flag | Default | Meaning |
| --- | --- | --- |
| `--resolution` | `0.05` | Map pixel size in meters (e.g. `0.05` = 5 cm per pixel). |
| `--fwd-min`, `--fwd-max` | `1.6`, `13.5` | Closest and farthest forward distance from the camera to project onto the map (meters). |
| `--lat` | `12.5` | Side-to-side half-width of the projected area per frame (meters). |
| `--prob-threshold` | `0.50` | Minimum weighted road score (`0` to `1`) for a cell to count as road. |
| `--min-mask-frac` | `0.12` | Skip frames where less than this fraction of the mask is road (filters blank/bad masks). |
| `--close-m` | `0.25` | Size in meters of the morphological close filter applied to the final road mask. |
| `--bridge-unseen-m` | `1.6` | Bridge narrow unseen blind spots (`m`) without crossing pixels observed as non-road (`0` disables). |
| `--edge-sigma` | `0.0` | Optional Gaussian edge blur sigma in pixels (`0` keeps crisp binary edges). |
| `--max-gsd` | `0.22` | Max ground meters per image pixel cutoff (`0` disables; suppresses grazing horizon spikes). |
| `--max-frames` | all | Maximum number of mask frames to process per camera. |

### LiDAR & 3D Segmentation Settings
| Flag | Default | Meaning |
| --- | --- | --- |
| `--lidar-resolution` | `0.05` | Top-down LiDAR image pixel size in meters. |
| `--min-range`, `--max-range` | `1.5`, `35.0` | Ignore LiDAR points closer than `min-range` or farther than `max-range` (meters). |
| `--stride` | `1` | Process every N-th LiDAR scan (e.g. `2` skips every other scan for faster runs). |
| `--max-scans` | all | Maximum number of LiDAR scans to process. |
| `--ipm-map` | `<output-dir>/ipm_road_map_green.png` | Road map image to overlay or replay (`lidar_topdown_overlay.py`, `play_gocart_in_lidar.py`). |
| `--ipm-meta` | `<output-dir>/ipm_road_map_metadata.json` | Metadata JSON matching `--ipm-map`. |
| `--output` | `<output-dir>/segmented_stitched_lidar.pcd` (or `<output-dir>/lidar_ipm_overlay.pcd`) | Output path for the `.pcd` or `.ply` point cloud. |
| `--pcd` | required (`lidar_topdown_overlay.py`) | Input single `.pcd`/`.ply` cloud in ENU coordinates (`lidar_topdown_overlay.py`, optional in `play_gocart_in_lidar.py`). |
| `--cloth-resolution`, `--cloth-threshold` | `0.5`, `0.14` | Inverted Cloth Simulation grid spacing and height cutoff (m). |
| `--ransac-tile-size`, `--ransac-distance` | `6.0`, `0.09` | Local Stage-2 RANSAC refinement tile size and inlier tolerance (m). |
| `--no-csf-ransac` | off | Fallback to `--ground-z-min`/`--ground-z-max` height band instead of CSF + Tiled RANSAC (`play_gocart_in_lidar.py`). |
| `--force-resegment` | off | Re-run CSF+RANSAC & IPM even when `--pcd` already contains segmented ground labels (`play_gocart_in_lidar.py`). |
| `--no-progressive-ground` | off | Light all pre-segmented green ground points at `t=0` instead of sequential reveal (`play_gocart_in_lidar.py`). |
| `--no-loop` | off | Pause cleanly at the end instead of continuously looping playback (`play_gocart_in_lidar.py`). |
| `--save-topdown-map` | off | Save the top-down path & road map PNG when playback exits (`play_gocart_in_lidar.py`). |
| `--no-topdown-map` | off | Disable the live 2D Top-Down Path & Road Map window / video inset (`play_gocart_in_lidar.py`). |
| `--ground-only-output` | off | Optional `.pcd`/`.ply` path to save only the labeled road points. |
| `--save-per-scan-dir` | off | Optional folder to save each segmented scan individually. |
| `--z-min`, `--z-max` | `-0.5`, `8.0` | Keep LiDAR points within this height range relative to the local ground (meters). |
| `--ground-z-min`, `--ground-z-max` | `-0.5`, `0.30` | Height band around the local ground counted as ground plane (meters). |
| `--road-alpha-threshold` | `0.5` | Green brightness cutoff (`0` to `1`) on the road map to count as drivable road. |
| `--ground-label` | `1` | Integer label written to drivable road points (`0` is non-road). |
| `--voxel-size` | `0.0` | Downsample voxel size in meters for the stitched cloud (`0` keeps all points). |

---

## Output Files

Saved inside `--output-dir`:
- `ipm_road_map_green.png` — Top-down green road map on a black background.
- `ipm_road_map_metadata.json` — Map bounds, resolution, camera stats, and origin coordinates.
- `lidar_topdown_map.png` — Top-down LiDAR intensity/height map.
- `lidar_ipm_overlay.pcd` — Input `--pcd` colored green on intersecting ground points (`label=1`) and blue elsewhere (`label=0`).
- `lidar_ipm_overlay.png` — LiDAR map with the green road map overlaid on top.
- `lidar_topdown_metadata.json` — LiDAR map bounds, scan counts, and resolution.
- `topdown_path_map.png` — Top-down LiDAR, road mask, and driven path map (when running `play_gocart_in_lidar.py` with `--output-dir` / `--save-topdown-map`).
- `segmented_stitched_lidar.pcd` — Combined 3D point cloud with labeled road points (when running `segment_lidar_ground_plane.py`).
- `segmented_stitched_lidar_metadata.json` — Point counts and settings used for the stitched cloud.

---

## Requirements & Tests

- Python 3.10+
- `numpy`
- `opencv-python` (`cv2`)

Run the test suite:
```bash
python3 -m unittest tests/test_pipeline.py
```
