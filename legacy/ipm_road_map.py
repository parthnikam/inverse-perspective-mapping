"""Generate LiDAR ground, drivable, and camera-on-cloud top-down GoCart maps."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
import ipm_map as M

GROUND_BAND = 0.15
PCD_RANGE_M = 30.0
PLANE_FIT_RANGE_M = 20.0
MAX_ODOM_GAP = 0.45
DEFAULT_OUT = Path(__file__).resolve().parent / "gocart_bev"
DEFAULT_CV_MAP = DEFAULT_OUT / "bev_road_binary.png"
DEFAULT_CV_GEOMETRY = DEFAULT_OUT / "bev_map_geometry.json"


class Grid:
    """Odom raster: row 0 is maximum x and column 0 is maximum y."""
    def __init__(self, res, xmin, xmax, ymin, ymax):
        self.res = float(res)
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        self.n_rows = int(math.ceil((self.xmax - self.xmin) / self.res))
        self.n_cols = int(math.ceil((self.ymax - self.ymin) / self.res))

    def cell(self, x, y):
        return (
            np.rint((self.xmax - x) / self.res).astype(np.int64),
            np.rint((self.ymax - y) / self.res).astype(np.int64),
        )


def read_ascii_pcd(path):
    """Read x/y/z and optional per-point nanosecond timestamps."""
    fields = None
    with path.open("r", encoding="ascii") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"missing DATA header in {path}")
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0].upper() == "FIELDS":
                fields = parts[1:]
            elif parts[0].upper() == "DATA":
                if len(parts) < 2 or parts[1].lower() != "ascii":
                    raise ValueError(f"only ASCII PCD is supported: {path}")
                break
        if fields is None:
            raise ValueError(f"missing FIELDS header in {path}")
        names = ("x", "y", "z")
        missing = [name for name in names if name not in fields]
        if missing:
            raise ValueError(f"missing PCD fields {missing} in {path}")
        usecols = [fields.index(name) for name in names]
        has_time = "timestamp" in fields
        if has_time:
            usecols.append(fields.index("timestamp"))
        values = np.loadtxt(stream, dtype=np.float64, usecols=usecols, ndmin=2)
    out = {name: values[:, i] for i, name in enumerate(names)}
    if has_time:
        out["timestamp"] = values[:, 3]
    return out


def slerp_vec(q0, q1, u):
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where((dot < 0.0)[:, None], -q1, q1)
    dot = np.abs(dot)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_angle = np.sin(angle)
    small = sin_angle < 1e-6
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * angle) / np.where(small, 1.0, sin_angle))
    w1 = np.where(small, u, np.sin(u * angle) / np.where(small, 1.0, sin_angle))
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotate_by_quaternion(points, quat):
    qv = quat[:, :3]
    cross = 2.0 * np.cross(qv, points)
    return points + quat[:, 3, None] * cross + np.cross(qv, cross)


def lidar_to_odom(path, R_lb, t_lb, odom):
    """Load and deskew one Livox scan into odom coordinates."""
    data = read_ascii_pcd(path)
    points = np.column_stack((data["x"], data["y"], data["z"]))
    if "timestamp" in data:
        stamps = np.rint(data["timestamp"]).astype(np.int64).astype(np.float64) * 1e-9
    else:
        stamps = np.full(len(points), M.stamp_seconds(path.stem), dtype=np.float64)
    keep = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 1e-5)
    keep &= np.isfinite(stamps) & (stamps >= odom.t[0]) & (stamps <= odom.t[-1])
    points, stamps = points[keep], stamps[keep]
    if not len(points):
        return None

    hi = np.searchsorted(odom.t, stamps, side="right")
    lo = np.clip(hi - 1, 0, len(odom.t) - 1)
    hi = np.clip(hi, 0, len(odom.t) - 1)
    gap = odom.t[hi] - odom.t[lo]
    usable = (gap <= MAX_ODOM_GAP) & ((gap > 0.0) | (np.abs(stamps - odom.t[lo]) <= 1e-6))
    if not np.any(usable):
        return None
    points, stamps = points[usable], stamps[usable]
    lo, hi, gap = lo[usable], hi[usable], gap[usable]
    u = np.divide(stamps - odom.t[lo], gap, out=np.zeros_like(stamps), where=gap > 0.0)
    quat = slerp_vec(odom.quat[lo], odom.quat[hi], u)
    xyz = (1.0 - u[:, None]) * odom.xyz[lo] + u[:, None] * odom.xyz[hi]
    points_base = (R_lb @ points.T).T + t_lb
    return rotate_by_quaternion(points_base, quat) + xyz


def fit_ground_plane(points, center_xy):
    """Fit z=a*x+b*y+c from low returns in spatial bins with robust refitting."""
    radius = np.linalg.norm(points[:, :2] - center_xy[None, :], axis=1)
    candidates = points[(radius >= 1.5) & (radius <= PLANE_FIT_RANGE_M)]
    if len(candidates) < 50:
        return None
    bins = np.floor(candidates[:, :2] / 0.75).astype(np.int64)
    _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    low_z = np.full(len(counts), np.inf, dtype=np.float64)
    np.minimum.at(low_z, inverse, candidates[:, 2])
    x_sum = np.bincount(inverse, weights=candidates[:, 0], minlength=len(counts))
    y_sum = np.bincount(inverse, weights=candidates[:, 1], minlength=len(counts))
    use = counts >= 2
    if int(use.sum()) < 8:
        return np.array([0.0, 0.0, float(np.percentile(candidates[:, 2], 10.0))])
    x, y = x_sum[use] / counts[use], y_sum[use] / counts[use]
    z = low_z[use]
    design = np.column_stack((x, y, np.ones_like(x)))
    coeff, *_ = np.linalg.lstsq(design, z, rcond=None)
    inlier = np.ones(len(z), dtype=bool)
    for _ in range(5):
        residual = z - design @ coeff
        center = float(np.median(residual[inlier]))
        mad = float(np.median(np.abs(residual[inlier] - center)))
        threshold = max(0.08, min(0.22, 2.8 * 1.4826 * mad))
        updated = np.abs(residual - center) <= threshold
        if int(updated.sum()) < 6:
            break
        inlier = updated
        coeff, *_ = np.linalg.lstsq(design[inlier], z[inlier], rcond=None)
    if not np.isfinite(coeff).all() or max(abs(coeff[0]), abs(coeff[1])) > 0.35:
        return np.array([0.0, 0.0, float(np.percentile(candidates[:, 2], 10.0))])
    return coeff


def accumulate_scan(points, center_xy, grid, cloud_count, ground_count, height_sum,
                    min_range, max_range):
    radius = np.linalg.norm(points[:, :2] - center_xy[None, :], axis=1)
    valid = np.isfinite(points).all(axis=1) & (radius >= min_range) & (radius <= max_range)
    if not np.any(valid):
        return 0, 0
    plane = fit_ground_plane(points, center_xy)
    if plane is None:
        return 0, 0
    selected = points[valid]
    rel_h = selected[:, 2] - (plane[0] * selected[:, 0] + plane[1] * selected[:, 1] + plane[2])
    rows, cols = grid.cell(selected[:, 0], selected[:, 1])
    valid_grid = ((rows >= 0) & (rows < grid.n_rows) &
                  (cols >= 0) & (cols < grid.n_cols))
    if not np.any(valid_grid):
        return 0, 0
    rows, cols, rel_h = rows[valid_grid], cols[valid_grid], rel_h[valid_grid]
    np.add.at(cloud_count, (rows, cols), 1)
    np.add.at(height_sum, (rows, cols), rel_h.astype(np.float32))
    ground = np.abs(rel_h) <= GROUND_BAND
    if np.any(ground):
        np.add.at(ground_count, (rows[ground], cols[ground]), 1)
    return int(valid_grid.sum()), int(ground.sum())


def save_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not write {path}")


def save_ground_segmentation_png(path, cloud_mask, ground_mask, cloud_color):
    """Color segmented ground green and preserve height colors for other returns."""
    image = cloud_color.copy()
    image[~cloud_mask] = 0
    image[ground_mask] = (30, 210, 30)
    save_png(path, image)


def save_pointcloud_drivable_map(path, drivable_mask):
    """Save binary ground candidates (white) on a black background."""
    save_png(path, drivable_mask.astype(np.uint8) * 255)


def save_pointcloud_overlay(path, cloud_color, drivable_mask):
    """Overlay LiDAR ground candidates in green on the height-colored cloud."""
    image = cloud_color.astype(np.float32) * 0.7
    image[drivable_mask] = 0.35 * image[drivable_mask] + np.array([20, 210, 40]) * 0.65
    save_png(path, np.clip(image, 0, 255).astype(np.uint8))


def remap_cv_map_to_cloud(cv_map_path, geometry_path, grid, crop):
    """Place the georeferenced CV road image into the pointcloud image grid."""
    cv_map = cv2.imread(str(cv_map_path), cv2.IMREAD_GRAYSCALE)
    if cv_map is None:
        raise FileNotFoundError(f"could not read CV map: {cv_map_path}")
    if not geometry_path.is_file():
        raise FileNotFoundError(f"missing {geometry_path}; run ipm_mask_map.py first")
    geo = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geo.get("frame") != "odom":
        raise ValueError(f"CV map must use the odom frame: {geometry_path}")
    cv_res = float(geo["resolution_m"])
    r0, r1, c0, c1 = crop
    rows, cols = np.indices((r1 - r0, c1 - c0), dtype=np.float32)
    world_x = grid.xmax - (r0 + rows) * grid.res
    world_y = grid.ymax - (c0 + cols) * grid.res
    src_row = (float(geo["row0_odom_x_m"]) - world_x) / cv_res
    src_col = (float(geo["col0_odom_y_m"]) - world_y) / cv_res
    return cv2.remap(cv_map, src_col.astype(np.float32), src_row.astype(np.float32),
                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0) >= 127


def save_cv_overlay(path, cloud_color, road_mask):
    """Overlay the camera road map in orange on the top-down pointcloud."""
    image = cloud_color.astype(np.float32) * 0.7
    image[road_mask] = 0.30 * image[road_mask] + np.array([0, 105, 255]) * 0.70
    save_png(path, np.clip(image, 0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=M.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cv-map", type=Path, default=DEFAULT_CV_MAP)
    parser.add_argument("--cv-geometry", type=Path, default=DEFAULT_CV_GEOMETRY)
    parser.add_argument("--res", type=float, default=0.10, help="LiDAR cell size in metres")
    parser.add_argument("--range", type=float, default=PCD_RANGE_M, dest="range_m")
    parser.add_argument("--min-range", type=float, default=0.75)
    parser.add_argument("--min-ground-hits", type=int, default=1)
    parser.add_argument("--max-scans", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.res <= 0 or args.range_m <= 0 or args.stride < 1:
        parser.error("--res, --range, and --stride must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.cv_map.is_file():
        raise FileNotFoundError("missing CV map: " + str(args.cv_map))
    if not args.cv_geometry.is_file():
        raise FileNotFoundError("run ipm_mask_map.py first to create " + str(args.cv_geometry))
    pcds = sorted((args.root / "pointclouds").glob("*.pcd"))[::args.stride]
    if args.max_scans is not None:
        pcds = pcds[:args.max_scans]
    if not pcds:
        raise FileNotFoundError("no PCD scans in " + str(args.root / "pointclouds"))
    tf = M.load_tf_static(args.root / "tf_static" / "data.csv")
    livox = tf.get("livox_frame")
    if not livox:
        raise RuntimeError("missing livox_frame transform in " + str(args.root / "tf_static" / "data.csv"))
    R_lb = M.quat_to_rot(*livox["q"])
    t_lb = np.asarray(livox["t"], dtype=np.float64)
    odom = M.Odom(args.root / "odom" / "data.csv")
    padding = args.range_m + 5.0
    xy = odom.xyz[:, :2]
    grid = Grid(args.res, xy[:, 0].min() - padding, xy[:, 0].max() + padding,
                xy[:, 1].min() - padding, xy[:, 1].max() + padding)
    if grid.n_rows * grid.n_cols > 20_000_000:
        raise RuntimeError(f"grid is {grid.n_rows}x{grid.n_cols}; increase --res")
    cloud_count = np.zeros((grid.n_rows, grid.n_cols), dtype=np.uint32)
    ground_count = np.zeros_like(cloud_count)
    height_sum = np.zeros((grid.n_rows, grid.n_cols), dtype=np.float32)

    print(f"Processing {len(pcds)} ASCII scans at {args.res:.2f} m/cell "
          f"({grid.n_rows}x{grid.n_cols} grid)")
    seen = ground = usable = skipped = 0
    for index, pcd in enumerate(pcds, 1):
        points = lidar_to_odom(pcd, R_lb, t_lb, odom)
        if points is None or not len(points):
            skipped += 1
            continue
        center, _, _ = odom.at(M.stamp_seconds(pcd.stem))
        n_cloud, n_ground = accumulate_scan(points, center[:2], grid, cloud_count,
                                            ground_count, height_sum, args.min_range,
                                            args.range_m)
        if n_cloud:
            usable += 1
            seen += n_cloud
            ground += n_ground
        else:
            skipped += 1
        if index % 100 == 0 or index == len(pcds):
            print(f"[{index}/{len(pcds)}] {usable} scans, {seen:,} returns, "
                  f"{ground:,} ground candidates")

    cloud_mask = cloud_count > 0
    rr, cc = np.nonzero(cloud_mask)
    if not len(rr):
        raise RuntimeError("no LiDAR points mapped; check timestamps and odometry")
    pad = max(1, int(round(1.0 / args.res)))
    r0, r1 = max(0, int(rr.min()) - pad), min(grid.n_rows, int(rr.max()) + pad + 1)
    c0, c1 = max(0, int(cc.min()) - pad), min(grid.n_cols, int(cc.max()) + pad + 1)
    crop = (r0, r1, c0, c1)
    count_crop = cloud_count[r0:r1, c0:c1]
    cloud_mask_crop = count_crop > 0
    ground_mask = ground_count[r0:r1, c0:c1] >= args.min_ground_hits
    height_crop = height_sum[r0:r1, c0:c1]
    mean_height = np.divide(height_crop, count_crop, out=np.zeros_like(height_crop),
                            where=count_crop > 0)
    height_u8 = np.clip((mean_height + 0.25) / 2.75 * 255.0, 0, 255).astype(np.uint8)
    cloud_color = cv2.applyColorMap(height_u8, cv2.COLORMAP_TURBO)
    cloud_color[~cloud_mask_crop] = 0

    save_ground_segmentation_png(args.out / "bev_ground_segmented.png",
                                 cloud_mask_crop, ground_mask, cloud_color)
    save_pointcloud_drivable_map(args.out / "bev_pointcloud_drivable.png", ground_mask)
    save_png(args.out / "bev_pointcloud_topdown.png", cloud_color)
    save_pointcloud_overlay(args.out / "bev_pointcloud_drivable_overlay.png",
                             cloud_color, ground_mask)
    cv_road = remap_cv_map_to_cloud(args.cv_map, args.cv_geometry, grid, crop)
    save_cv_overlay(args.out / "bev_cv_pointcloud_overlay.png", cloud_color, cv_road)

    geometry = {
        "frame": "odom",
        "resolution_m": args.res,
        "row0_odom_x_m": float(grid.xmax - r0 * args.res),
        "col0_odom_y_m": float(grid.ymax - c0 * args.res),
        "row_axis": "negative_x",
        "column_axis": "negative_y",
        "height_px": int(r1 - r0),
        "width_px": int(c1 - c0),
        "crop_origin_rc": [int(r0), int(c0)],
    }
    (args.out / "bev_pointcloud_geometry.json").write_text(
        json.dumps(geometry, indent=2) + chr(10), encoding="utf-8")
    print("Wrote ground segmentation, pointcloud drivable/top-down maps, and both overlays.")
    print(f"Mapped {usable}/{len(pcds)} scans ({skipped} skipped): "
          f"{seen:,} returns, {ground:,} ground candidates.")


if __name__ == "__main__":
    main()
