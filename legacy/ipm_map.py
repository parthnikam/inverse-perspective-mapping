"""Offline inverse-perspective-mapping BEV mosaic from the gocart extract.

Each `images/left` frame is warped onto a ground-plane grid in the odom frame
(classic IPM: ray-plane hits at z = odom ground height) with `cv2.remap`, and
all per-frame BEVs are mean-blended into one map PNG. Pose comes from
`odom/data.csv` interpolated at the image filename timestamps, with the
camera mount from `tf_static`. No segmentation, no depth — pure IPM.

Run from the repo root:  python inverse_perspective_mapping/ipm_map.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path.home() / "Downloads" / "GocartData"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# URDF zedxgs_*_camera_link is x fwd, y right, z down; flip to x fwd, y left, z up.
_URDF_LINK_FLIP = np.diag([1.0, -1.0, -1.0])


def _parse_floats(field) -> list[float]:
    if isinstance(field, list):
        return [float(v) for v in field]
    return [float(v) for v in str(field).strip("[]").replace("\n", " ").split()]


def stamp_seconds(stem: str) -> float:
    return (
        datetime.strptime(stem, "%Y%m%d_%H%M%S_%f")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def load_camera_info(path: Path) -> tuple[float, float, float, float, int, int]:
    with path.open(encoding="utf-8", newline="") as f:
        msg = json.loads(next(csv.DictReader(f))["message_json"])
    k = _parse_floats(msg["k"])
    return k[0], k[4], k[2], k[5], int(msg["width"]), int(msg["height"])


def load_tf_static(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            # If the file follows the original ROSbag CSV format with a JSON message, use that.
            if "message_json" in row:
                for tfm in json.loads(row["message_json"])["transforms"]:
                    tr = tfm["transform"]
                    out[tfm["child_frame_id"]] = {
                        "t": np.array(
                            [tr["translation"]["x"], tr["translation"]["y"], tr["translation"]["z"]],
                            dtype=np.float64,
                        ),
                        "q": (
                            tr["rotation"]["x"], tr["rotation"]["y"],
                            tr["rotation"]["z"], tr["rotation"]["w"],
                        ),
                    }
            else:
                # Fallback for simple CSV with explicit columns.
                child = row.get("child_frame") or row.get("child_frame_id")
                if not child:
                    continue
                out[child] = {
                    "t": np.array(
                        [float(row["x"]), float(row["y"]), float(row["z"])],
                        dtype=np.float64,
                    ),
                    "q": (
                        float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"]),
                    ),
                }
    return out


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 1e-12 else 0.0
    x, y, z, w = qx, qy, qz, qw
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
    else:
        th = math.acos(np.clip(dot, -1.0, 1.0))
        q = math.sin((1 - u) * th) / math.sin(th) * q0 + math.sin(u * th) / math.sin(th) * q1
    return q / np.linalg.norm(q)


class Odom:
    def __init__(self, path: Path):
        ts, xyzs, quats = [], [], []
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if "message_json" in row:
                    # Original ROSbag CSV format
                    msg = json.loads(row["message_json"])
                    stamp = msg["header"]["stamp"]
                    p, o = msg["pose"]["pose"]["position"], msg["pose"]["pose"]["orientation"]
                    ts.append(int(stamp["sec"]) + int(stamp["nanosec"]) * 1e-9)
                    xyzs.append((p["x"], p["y"], p["z"]))
                    quats.append((o["x"], o["y"], o["z"], o["w"]))
                else:
                    # Plain CSV format (e.g., GPS data)
                    # Expect columns: timestamp_ns, latitude, longitude, altitude, ...
                    # Use latitude as X, longitude as Y, altitude as Z.
                    # Yaw unknown => set to zero orientation (identity quaternion).
                    try:
                        ts.append(float(row["timestamp_ns"]) * 1e-9)
                    except KeyError:
                        # Fallback: if column named 'timestamp' or similar
                        ts.append(float(row.get("timestamp", 0)))
                    xyzs.append((
                        float(row.get("latitude", 0.0)),
                        float(row.get("longitude", 0.0)),
                        float(row.get("altitude", 0.0)),
                    ))
                    quats.append((0.0, 0.0, 0.0, 1.0))
        if len(ts) < 2:
            raise RuntimeError(f"need >=2 /odom poses in {path}")
        t = np.asarray(ts, dtype=np.float64)
        order = np.argsort(t)
        self.t = t[order]
        self.xyz = np.asarray(xyzs, dtype=np.float64)[order]
        self.quat = np.asarray(quats, dtype=np.float64)[order]
        # Compute yaw from quaternion; identity quaternion yields zero yaw.
        self.yaws = np.arctan2(
            2.0 * (self.quat[:, 3] * self.quat[:, 2] + self.quat[:, 0] * self.quat[:, 1]),
            1.0 - 2.0 * (self.quat[:, 1] ** 2 + self.quat[:, 2] ** 2),
        )

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        j = int(np.searchsorted(self.t, t, side="left"))
        j = min(max(j, 1), len(self.t) - 1)
        t0, t1 = float(self.t[j - 1]), float(self.t[j])
        u = float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0)) if t1 > t0 else 0.0
        xyz = (1.0 - u) * self.xyz[j - 1] + u * self.xyz[j]
        quat = slerp(self.quat[j - 1], self.quat[j], u)
        return xyz, quat, float(self.yaws[j - 1] + u * (self.yaws[j] - self.yaws[j - 1]))


class Mosaic:
    """Mean-blend accumulator over an odom-frame grid (row 0 = +x max)."""

    def __init__(self, res: float, xmin: float, xmax: float, ymin: float, ymax: float):
        self.res = res
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        self.n_rows = int(math.ceil((xmax - xmin) / res))
        self.n_cols = int(math.ceil((ymax - ymin) / res))
        self.sum = np.zeros((self.n_rows, self.n_cols, 3), np.float32)
        self.count = np.zeros((self.n_rows, self.n_cols), np.float32)
        self.path_xy: list[tuple[float, float]] = []

    def cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.rint((self.xmax - x) / self.res).astype(np.int64)
        c = np.rint((self.ymax - y) / self.res).astype(np.int64)
        return r, c

    def add(
        self,
        bgr: np.ndarray,
        xw: np.ndarray,
        yw: np.ndarray,
        ok: np.ndarray,
    ) -> None:
        r, c = self.cell(xw, yw)
        inside = ok & (r >= 0) & (r < self.n_rows) & (c >= 0) & (c < self.n_cols)
        if not np.any(inside):
            return
        flat = (r[inside] * self.n_cols + c[inside]).astype(np.int64)
        self.sum.reshape(-1, 3)[flat] += bgr[inside].astype(np.float32)
        self.count.reshape(-1)[flat] += 1.0

    def render(self, path_xy: list[tuple[float, float]]) -> np.ndarray:
        bgr = np.zeros((self.n_rows, self.n_cols, 3), np.uint8)
        hit = self.count > 0
        mean = self.sum[hit] / self.count[hit][:, None]
        bgr[hit] = np.clip(mean, 0, 255).astype(np.uint8)
        rr, cc = np.nonzero(hit)
        for x, y in path_xy:
            rr = np.append(rr, int(round((self.xmax - x) / self.res)))
            cc = np.append(cc, int(round((self.ymax - y) / self.res)))
        r0, r1 = max(0, int(rr.min()) - 20), min(self.n_rows, int(rr.max()) + 20)
        c0, c1 = max(0, int(cc.min()) - 20), min(self.n_cols, int(cc.max()) + 20)
        bgr = bgr[r0:r1, c0:c1]
        vis = cv2.resize(bgr, (bgr.shape[1] * 2, bgr.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        for x, y in path_xy:
            c = int(round((self.ymax - y) / self.res) - c0) * 2
            r = int(round((self.xmax - x) / self.res) - r0) * 2
            if 0 <= r < vis.shape[0] and 0 <= c < vis.shape[1]:
                cv2.circle(vis, (c, r), 3, (0, 255, 0), -1)
        return vis


def project_window(
    x0: float, y0: float, z_ground: float, yaw: float,
    R_c: np.ndarray, t_c: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    fwd: tuple[float, float],
    lat: float,
    res: float,
    margin: int,
    horizon_frac: float,
    img_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """IPM: local ground window (rows forward, cols left) -> image pixels.

    Returns the pixel maps and the odom xy coordinates of each cell.
    """
    h, w = img_shape
    xf = fwd[0] + (np.arange(int(round((fwd[1] - fwd[0]) / res))) + 0.5) * res
    yf = -lat + (np.arange(int(round(2 * lat / res))) + 0.5) * res
    XF, YF = np.meshgrid(xf, yf, indexing="ij")
    c, s = math.cos(yaw), math.sin(yaw)
    xw = x0 + c * XF - s * YF
    yw = y0 + s * XF + c * YF
    p_odom = np.stack([xw, yw, np.full_like(xw, z_ground)]).reshape(3, -1)
    Xc = (R_c.T @ (p_odom - t_c.reshape(3, 1))).reshape(3, *XF.shape)
    xo, yo, zo = -Xc[1], -Xc[2], Xc[0]
    valid = zo > 0.15
    u = fx * xo / np.maximum(zo, 1e-6) + cx
    v = fy * yo / np.maximum(zo, 1e-6) + cy
    ok = valid & (u >= margin) & (u < w - 1 - margin) & (v >= horizon_frac * h) & (v < h - 1)
    return u, v, xw, yw, ok


def warp_frame(
    bgr: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    R_c: np.ndarray, t_c: np.ndarray,
    x0: float, y0: float, z_ground: float,
    yaw: float,
    fwd: tuple[float, float],
    lat: float,
    res: float,
    margin: int,
    horizon_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """IPM: sample the image at each ground-plane cell of the local window."""
    u, v, xw, yw, ok = project_window(
        x0, y0, z_ground, yaw, R_c, t_c, fx, fy, cx, cy,
        fwd, lat, res, margin, horizon_frac, bgr.shape[:2],
    )
    patch = cv2.remap(bgr, u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST, borderValue=0)
    patch[~ok] = 0
    return patch, xw, yw, ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--res", type=float, default=0.10, help="map cell size (m)")
    ap.add_argument("--fwd-min", type=float, default=0.3)
    ap.add_argument("--fwd-max", type=float, default=14.0)
    ap.add_argument("--lat", type=float, default=8.0, help="half lateral extent (m)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--frames-dir", type=Path, default=None, help="save per-frame BEVs here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    root = args.root
    left_dir = root / "images" / "left"
    stems = sorted(p for p in left_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not stems:
        raise RuntimeError(f"no images in {left_dir}")

    fx, fy, cx, cy, w, h = load_camera_info(
        root / "zed_left" / "zed_lean_camera_node" / "rgb" / "camera_info" / "data.csv"
    )
    tf = load_tf_static(root / "tf_static" / "data.csv")
    mount = tf.get("zedxgs_left_camera_link")
    if mount is None:
        mount = next((v for k, v in tf.items() if "left_camera_link" in k), None)
    if mount is None:
        raise RuntimeError("no left camera mount in tf_static")
    base = tf.get("base_link")
    base_h = float(base["t"][2]) if base is not None else 0.1
    R_bc = quat_to_rot(*mount["q"]) @ _URDF_LINK_FLIP
    t_bc = np.asarray(mount["t"], dtype=np.float64)
    print(f"camera {w}x{h}, K=({fx:.1f}, {fy:.1f}, {cx:.1f}, {cy:.1f}), base height {base_h:.3f} m")

    odom = Odom(root / "odom" / "data.csv")
    xy = odom.xyz[:, :2]
    margin_m = 5.0
    mosaic = Mosaic(
        args.res,
        xy[:, 0].min() - margin_m, xy[:, 0].max() + margin_m,
        xy[:, 1].min() - margin_m, xy[:, 1].max() + margin_m,
    )
    print(
        f"map {mosaic.n_rows}x{mosaic.n_cols} cells @ {args.res:.2f} m "
        f"({mosaic.n_rows * args.res:.0f} x {mosaic.n_cols * args.res:.0f} m)"
    )

    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)

    n = len(stems) if args.max_frames is None else min(len(stems), args.max_frames)
    skipped_past_odom = 0
    for idx in range(n):
        stem_path = stems[idx]
        t = stamp_seconds(stem_path.stem)
        if t > odom.t[-1]:
            skipped_past_odom += 1
            continue
        xyz, quat, yaw = odom.at(t)
        R_ob = quat_to_rot(*quat)
        R_c = R_ob @ R_bc
        t_c = xyz + R_ob @ t_bc
        z_ground = float(xyz[2]) - base_h

        bgr = cv2.imread(str(stem_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"warning: unreadable {stem_path}")
            continue
        patch, xw, yw, ok = warp_frame(
            bgr, fx, fy, cx, cy, R_c, t_c,
            float(xyz[0]), float(xyz[1]), z_ground, yaw,
            (args.fwd_min, args.fwd_max), args.lat, args.res, 8, 0.42,
        )
        mosaic.add(patch, xw, yw, ok)
        mosaic.path_xy.append((float(xyz[0]), float(xyz[1])))
        if args.frames_dir is not None:
            cv2.imwrite(str(args.frames_dir / f"{stem_path.stem}_bev.png"), patch)
        if (idx + 1) % 100 == 0 or idx + 1 == n:
            print(f"[{idx + 1}/{n}] frames warped, {int((mosaic.count > 0).sum())} cells covered")

    vis = mosaic.render(mosaic.path_xy)
    if skipped_past_odom:
        print(
            f"skipped {skipped_past_odom} frames past the last /odom pose "
            f"({odom.t[-1]:.0f}); they would smear the map end"
        )
    out_png = args.out / "bev_map_blended.png"
    cv2.imwrite(str(out_png), vis)
    cov = np.clip(mosaic.count / max(mosaic.count.max(), 1.0) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(args.out / "bev_map_coverage.png"), cv2.applyColorMap(cov, cv2.COLORMAP_VIRIDIS))
    print(f"wrote {out_png} and bev_map_coverage.png ({vis.shape[1]}x{vis.shape[0]} px)")


if __name__ == "__main__":
    main()
