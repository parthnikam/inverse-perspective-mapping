"""Point-cloud file I/O: binary/ASCII .pcd reader and streaming .pcd/.ply writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_pcd_xyzi(path: Path) -> np.ndarray:
    """Read binary or ASCII .pcd file and return Nx4 float32 (x, y, z, intensity)."""
    fields: list[str] = []
    sizes: list[int] = []
    counts: list[int] = []
    n_points = 0
    data_mode = "ascii"

    with path.open("rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("FIELDS"):
                fields = line.split()[1:]
            elif line.startswith("SIZE"):
                sizes = [int(v) for v in line.split()[1:]]
            elif line.startswith("COUNT"):
                counts = [int(v) for v in line.split()[1:]]
            elif line.startswith("POINTS"):
                n_points = int(line.split()[1])
            elif line.startswith("DATA"):
                data_mode = line.split()[1].lower()
                break

        if n_points == 0:
            return np.empty((0, 4), dtype=np.float32)

        n_cols = sum(counts) if counts else len(fields)
        if data_mode == "binary":
            stride = sum(s * c for s, c in zip(sizes, counts or [1] * len(sizes))) if sizes else n_cols * 4
            raw = f.read(n_points * stride)
            arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, n_cols)
        else:
            arr = np.loadtxt(f, dtype=np.float32).reshape(-1, n_cols)

    ix = fields.index("x") if "x" in fields else 0
    iy = fields.index("y") if "y" in fields else 1
    iz = fields.index("z") if "z" in fields else 2
    if "intensity" in fields:
        ii = fields.index("intensity")
        out = arr[:, [ix, iy, iz, ii]].astype(np.float32, copy=False)
    else:
        out = np.column_stack((arr[:, [ix, iy, iz]], np.ones(len(arr), dtype=np.float32)))
    return out[np.isfinite(out).all(axis=1)]


def _pack_rgb_float32(rgb: np.ndarray) -> np.ndarray:
    """Pack Nx3 uint8 RGB into PCL-compatible float32 (0x00RRGGBB bits)."""
    rgb_u32 = (
        (rgb[:, 0].astype(np.uint32) << 16)
        | (rgb[:, 1].astype(np.uint32) << 8)
        | rgb[:, 2].astype(np.uint32)
    )
    return np.frombuffer(rgb_u32.tobytes(), dtype=np.float32).copy()


class PointCloudStreamWriter:
    """Stream chunks of labeled 3D points into a binary .pcd or .ply file."""

    _PCD_DTYPE = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("label", "<u4"),
        ("rgb", "<f4"),
    ])

    _PLY_DTYPE = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("label", "<i4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ])

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.ext = output_path.suffix.lower()
        if self.ext not in (".pcd", ".ply"):
            raise ValueError(f"Unsupported output extension '{self.ext}'; use .pcd or .ply.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.output_path.open("wb")
        self.count = 0
        self._write_header(0)

    def _build_header(self, count: int) -> bytes:
        if self.ext == ".pcd":
            return (
                "# .PCD v0.7 - Point Cloud Data file format\n"
                "VERSION 0.7\n"
                "FIELDS x y z intensity label rgb\n"
                "SIZE 4 4 4 4 4 4\n"
                "TYPE F F F F U F\n"
                "COUNT 1 1 1 1 1 1\n"
                f"WIDTH {count:012d}\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                f"POINTS {count:012d}\n"
                "DATA binary\n"
            ).encode("ascii")

        return (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {count:012d}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float intensity\n"
            "property int label\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")

    def _write_header(self, count: int) -> None:
        self._file.seek(0)
        self._file.write(self._build_header(count))

    def write_chunk(
        self,
        xyz: np.ndarray,
        intensity: np.ndarray,
        labels: np.ndarray,
        rgb: np.ndarray,
    ) -> None:
        n = len(xyz)
        if n == 0:
            return

        if self.ext == ".pcd":
            arr = np.empty(n, dtype=self._PCD_DTYPE)
            arr["x"] = xyz[:, 0].astype(np.float32, copy=False)
            arr["y"] = xyz[:, 1].astype(np.float32, copy=False)
            arr["z"] = xyz[:, 2].astype(np.float32, copy=False)
            arr["intensity"] = intensity.astype(np.float32, copy=False)
            arr["label"] = labels.astype(np.uint32, copy=False)
            arr["rgb"] = _pack_rgb_float32(rgb)
        else:
            arr = np.empty(n, dtype=self._PLY_DTYPE)
            arr["x"] = xyz[:, 0].astype(np.float32, copy=False)
            arr["y"] = xyz[:, 1].astype(np.float32, copy=False)
            arr["z"] = xyz[:, 2].astype(np.float32, copy=False)
            arr["intensity"] = intensity.astype(np.float32, copy=False)
            arr["label"] = labels.astype(np.int32, copy=False)
            arr["red"] = rgb[:, 0]
            arr["green"] = rgb[:, 1]
            arr["blue"] = rgb[:, 2]

        self._file.write(arr.tobytes())
        self.count += n

    def close(self) -> int:
        if not self._file.closed:
            self._write_header(self.count)
            self._file.close()
        return self.count

    def __enter__(self) -> PointCloudStreamWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
