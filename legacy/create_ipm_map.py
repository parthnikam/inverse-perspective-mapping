import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
import csv

import cv2
import numpy as np

import ipm_map as M

# Reuse Grid and FusedYaw from ipm_mask_map (duplicated here for self‑containment)

class Grid:
    """Lightweight odom-frame raster geometry (no color mosaic allocation)."""

    def __init__(self, res: float, xmin: float, xmax: float, ymin: float, ymax: float):
        self.res = res
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        self.n_rows = int(math.ceil((xmax - xmin) / res))
        self.n_cols = int(math.ceil((ymax - ymin) / res))

    def cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.rint((self.xmax - x) / self.res).astype(np.int64)
        c = np.rint((self.ymax - y) / self.res).astype(np.int64)
        return r, c


class FusedYaw:
    """High‑rate Livox gyro fusion with odom heading corrections."""

    def __init__(self, imu_path: Path, odom: M.Odom):
        times, rates = [], []
        with imu_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if "message_json" in row:
                    msg = json.loads(row["message_json"])
                    stamp = msg["header"]["stamp"]
                    times.append(int(stamp["sec"]) + int(stamp["nanosec"]) * 1e-9)
                    rates.append(float(msg["angular_velocity"]["z"]))
                else:
                    # Plain CSV format with timestamp_ns and angular_z columns
                    try:
                        ts = float(row["timestamp_ns"]) * 1e-9
                    except KeyError:
                        # Fallback to generic timestamp column if named differently
                        ts = float(row.get("timestamp", 0)) * 1e-9
                    times.append(ts)
                    # angular velocity around Z axis column may be named angular_z
                    rate = float(row.get("angular_z", 0.0))
                    rates.append(rate)
        self.t = np.asarray(times, dtype=np.float64)
        rate = np.asarray(rates, dtype=np.float64)
        if len(self.t) < 2:
            raise RuntimeError(f"not enough Livox IMU samples in {imu_path}")
        self.integral = np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(self.t))]
        odom_yaw = np.unwrap(odom.yaws)
        g_at_odom = np.interp(odom.t, self.t, self.integral)
        dt = np.diff(odom.t)
        bias_samples = (np.diff(g_at_odom) - np.diff(odom_yaw)) / np.maximum(dt, 1e-6)
        usable = (dt > 0.05) & (dt < 0.5)
        self.bias = float(np.median(bias_samples[usable])) if np.any(usable) else 0.0
        self.integral -= self.bias * (self.t - self.t[0])
        self.origin = float(odom_yaw[0] - np.interp(odom.t[0], self.t, self.integral))
        self.integral += self.origin
        correction = odom_yaw - np.interp(odom.t, self.t, self.integral)
        self.correction_t = odom.t
        self.correction = correction

    def at(self, t: float) -> float:
        integrated = float(np.interp(t, self.t, self.integral))
        corr = float(np.interp(t, self.correction_t, self.correction))
        return integrated + corr


def filename_seconds(stem: str) -> float:
    """Convert mask filename stem to timestamp (seconds since epoch).
    Expected formats:
    - "YYYYMMDD_HHMMSS_microseconds" (original)
    - "<index>_<timestamp_ns>" where timestamp is nanoseconds since epoch.
    """
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S_%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        # Fallback: split on '_' and interpret last part as nanoseconds
        parts = stem.split('_')
        if len(parts) >= 2:
            try:
                ns = int(parts[-1])
                return ns * 1e-9
            except ValueError:
                pass
        raise


def load_odom(path: Path) -> M.Odom:
    return M.Odom(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create inverse‑perspective‑mapping road mask raster.")
    ap.add_argument("data_root", type=Path, help="Root folder containing dataset sub‑folders.")
    ap.add_argument("--output", type=Path, default=Path("ipm_bev"), help="Output directory for raster and geometry.")
    ap.add_argument("--resolution", type=float, default=0.05, help="Map resolution in metres per pixel.")
    ap.add_argument("--fwd-min", type=float, default=0.4)
    ap.add_argument("--fwd-max", type=float, default=8.0)
    ap.add_argument("--lat", type=float, default=7.0, help="Half‑width of each camera view (metres).")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--mask-threshold", type=int, default=127)
    ap.add_argument("--max-odom-gap", type=float, default=0.5,
                    help="Skip masks bracketed by odometry poses farther apart than this (seconds).")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    root = args.data_root
    # Load camera intrinsics from calibration.json (single front camera)
    calib_path = args.data_root / "camera_info" / "calibration.json"
    if not calib_path.is_file():
        sys.stderr.write(f"Error: Calibration file {calib_path} not found.\n")
        sys.exit(1)
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    # K is a 3x3 row-major list
    K = calib.get("K", [])
    if len(K) < 9:
        sys.stderr.write("Error: Calibration K matrix incomplete.\n")
        sys.exit(1)
    fx, fy = float(K[0]), float(K[4])
    cx, cy = float(K[2]), float(K[5])
    width, height = int(calib.get("width", 0)), int(calib.get("height", 0))
    if fx == 0 or fy == 0:
        # Fallback: use approximate focal lengths based on image dimensions
        sys.stderr.write("Warning: zero intrinsics in calibration; using approximate values.\n")
        fx = float(width) * 0.9
        fy = float(height) * 0.9
    # Pack intrinsics dict to mimic original structure for compatibility
    intrinsics = {"front": {"fx": fx, "fy": fy, "cx": cx, "cy": cy}}

    tf = M.load_tf_static(root / "tf" / "tf_static.csv")
    # Choose odometry source: prefer GPS if available, otherwise fall back to IMU CSV.
    gps_path = root / "gps" / "gps.csv"
    imu_path = root / "imu" / "imu.csv"
    odom_path = gps_path if gps_path.is_file() else imu_path
    odom = load_odom(odom_path)
    fused_yaw = FusedYaw(imu_path, odom)
    xy = odom.xyz[:, :2]
    margin = 5.0
    grid = Grid(args.resolution, xy[:, 0].min() - margin, xy[:, 0].max() + margin,
                xy[:, 1].min() - margin, xy[:, 1].max() + margin)
    hits = np.zeros((grid.n_rows, grid.n_cols), np.float32)
    seen = np.zeros_like(hits)
    base = tf.get("base_link")
    base_h = float(base["t"][2]) if base else 0.1
    # Use image dimensions from calibration data
    total = skipped = skipped_gap = processed = 0
    # Process front camera masks (single side)
    side = "front"
    child = "camera_optical_frame"
    mask_dir = root / "camera_mask"
    # Include both PNG and JPG mask files
    masks = sorted(list(mask_dir.glob("*.png")) + list(mask_dir.glob("*.jpg")))
    if args.max_frames is not None:
        masks = masks[:args.max_frames]
    mount = tf.get(child)
    if not mount:
        sys.stderr.write(f"Error: missing static transform for {child}\n")
        sys.exit(1)
    R_bc = M.quat_to_rot(*mount["q"]) @ M._URDF_LINK_FLIP
    t_bc = np.asarray(mount["t"], dtype=np.float64)
    fx, fy, cx, cy = (float(intrinsics[side][k]) for k in ("fx", "fy", "cx", "cy"))
    if fx == 0 or fy == 0:
        sys.stderr.write(f"Warning: zero intrinsics for {side}; using approximate values.\n")
        fx = float(width) * 0.9
        fy = float(height) * 0.9
    total += len(masks)
    for idx, path in enumerate(masks):
            t = filename_seconds(path.stem)
            if t < odom.t[0] or t > odom.t[-1]:
                skipped += 1
                continue
            j = int(np.searchsorted(odom.t, t, side="left"))
            j = min(max(j, 1), len(odom.t) - 1)
            if odom.t[j] - odom.t[j - 1] > args.max_odom_gap:
                skipped_gap += 1
                continue
            xyz, quat, odom_heading = odom.at(t)
            yaw = fused_yaw.at(t)
            R_ob = M.quat_to_rot(*quat)
            correction = yaw - odom_heading
            c, s = math.cos(correction), math.sin(correction)
            R_ob = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_ob
            R_c = R_ob @ R_bc
            t_c = xyz + R_ob @ t_bc
            u, v, xw, yw, ok = M.project_window(
                float(xyz[0]), float(xyz[1]), float(xyz[2] - base_h), yaw,
                R_c, t_c, fx, fy, cx, cy,
                (args.fwd_min, args.fwd_max), args.lat, args.resolution,
                2, 0.35, (height, width),
            )
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (height, width):
                continue
            road = cv2.remap(mask, u.astype(np.float32), v.astype(np.float32),
                             cv2.INTER_NEAREST, borderValue=0) >= args.mask_threshold
            road &= ok
            rr, cc = grid.cell(xw, yw)
            inside = ok & (rr >= 0) & (rr < grid.n_rows) & (cc >= 0) & (cc < grid.n_cols)
            flat = (rr[inside] * grid.n_cols + cc[inside]).astype(np.int64)
            np.add.at(seen.reshape(-1), flat, 1.0)
            road_inside = inside & road
            flat_road = (rr[road_inside] * grid.n_cols + cc[road_inside]).astype(np.int64)
            np.add.at(hits.reshape(-1), flat_road, 1.0)
            processed += 1
            if (idx + 1) % 200 == 0:
                print(f"{side}: {idx + 1}/{len(masks)} masks, {processed} poses accumulated")

    prob = np.divide(hits, seen, out=np.zeros_like(hits), where=seen > 0)
    valid = seen > 0
    rr, cc = np.nonzero(valid)
    if rr.size == 0:
        raise RuntimeError("no mask samples projected; check timestamps and odometry coverage")
    pad = 20
    r0, r1 = max(0, rr.min() - pad), min(grid.n_rows, rr.max() + pad + 1)
    c0, c1 = max(0, cc.min() - pad), min(grid.n_cols, cc.max() + pad + 1)
    geometry = {
        "frame": "odom",
        "resolution_m": args.resolution,
        "row0_odom_x_m": float(grid.xmax - r0 * args.resolution),
        "col0_odom_y_m": float(grid.ymax - c0 * args.resolution),
        "row_axis": "negative_x",
        "column_axis": "negative_y",
        "height_px": int(r1 - r0),
        "width_px": int(c1 - c0),
        "crop_origin_rc": [int(r0), int(c0)],
    }
    (args.output / "ipm_map_geometry.json").write_text(json.dumps(geometry, indent=2) + "\n", encoding="utf-8")
    gray = np.zeros_like(prob, np.uint8)
    gray[valid] = np.clip(prob[valid] * 255, 0, 255).astype(np.uint8)
    gray = gray[r0:r1, c0:c1]
    cv2.imwrite(str(args.output / "ipm_road_probability.png"), gray)
    road = (gray >= 140).astype(np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count_crop = seen[r0:r1, c0:c1]
    road[count_crop == 0] = 0
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    clean = np.zeros_like(road)
    for label in range(1, nlab):
        if stats[label, cv2.CC_STAT_AREA] >= 6:
            clean[labels == label] = 255
    cv2.imwrite(str(args.output / "ipm_road_binary.png"), clean)
    coverage = np.clip(np.log1p(seen[r0:r1, c0:c1]) / np.log1p(max(float(seen.max()), 1.0)) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(args.output / "ipm_coverage.png"), cv2.applyColorMap(coverage, cv2.COLORMAP_VIRIDIS))
    print(f"Processed {processed}/{total} masks; skipped {skipped} outside odom coverage and {skipped_gap} across odom gaps > {args.max_odom_gap:.2f}s.")
    print(f"Wrote {args.output / 'ipm_road_binary.png'}, ipm_road_probability.png, and ipm_coverage.png")

if __name__ == "__main__":
    main()
