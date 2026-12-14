"""Point-cloud file I/O: binary/ASCII .pcd reader and streaming .pcd/.ply writer."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


_PCD_TYPE_MAP = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("I", 8): "<i8",
    ("U", 1): "u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("U", 8): "<u8",
}


def _build_pcd_struct_dtype(
    fields: list[str],
    sizes: list[int],
    types: list[str],
    counts: list[int],
) -> np.dtype:
    """Construct a packed NumPy structured dtype matching PCD FIELDS/SIZE/TYPE/COUNT."""
    n = len(fields)
    eff_sizes = sizes if len(sizes) == n else [4] * n
    eff_types = types if len(types) == n else ["F"] * n
    eff_counts = counts if len(counts) == n else [1] * n

    descr: list[tuple] = []
    for name, sz, tp, cnt in zip(fields, eff_sizes, eff_types, eff_counts):
        np_t = _PCD_TYPE_MAP.get((tp.upper(), int(sz)))
        if np_t is None:
            raise ValueError(f"Unsupported PCD field '{name}' with TYPE={tp!r}, SIZE={sz}")
        if cnt == 1:
            descr.append((name, np_t))
        else:
            descr.append((name, np_t, (int(cnt),)))
    return np.dtype(descr, align=False)


def _lzf_decompress(data: bytes, expected_size: int) -> bytes:
    """Decompress PCL binary_compressed LZF payload."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            run = ctrl + 1
            out.extend(data[i : i + run])
            i += run
        else:
            length = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += data[i]
                i += 1
            ref -= data[i]
            i += 1
            length += 2
            for _ in range(length):
                out.append(out[ref])
                ref += 1
    if expected_size > 0 and len(out) != expected_size:
        raise RuntimeError(f"LZF decompression length mismatch: got {len(out)}, expected {expected_size}")
    return bytes(out)


def _read_pcd_header(f) -> tuple[list[str], list[int], list[str], list[int], int, str]:
    fields: list[str] = []
    sizes: list[int] = []
    types: list[str] = []
    counts: list[int] = []
    n_points = 0
    data_mode = "ascii"
    while True:
        raw_line = f.readline()
        if not raw_line:
            break
        line = raw_line.decode("ascii", errors="ignore").strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("FIELDS"):
            fields = line.split()[1:]
        elif line.startswith("SIZE"):
            sizes = [int(v) for v in line.split()[1:]]
        elif line.startswith("TYPE"):
            types = line.split()[1:]
        elif line.startswith("COUNT"):
            counts = [int(v) for v in line.split()[1:]]
        elif line.startswith("POINTS"):
            n_points = int(line.split()[1])
        elif line.startswith("DATA"):
            data_mode = line.split()[1].lower()
            break
    return fields, sizes, types, counts, n_points, data_mode


def _decode_pcd_payload(
    f,
    fields: list[str],
    sizes: list[int],
    types: list[str],
    counts: list[int],
    n_points: int,
    data_mode: str,
    path: Path,
) -> dict[str, np.ndarray]:
    """Decode binary, binary_compressed, or ascii PCD body into per-field NumPy arrays."""
    eff_sizes = sizes if len(sizes) == len(fields) else [4] * len(fields)
    eff_types = types if len(types) == len(fields) else ["F"] * len(fields)
    eff_counts = counts if len(counts) == len(fields) else [1] * len(fields)

    if data_mode == "binary":
        struct_dt = _build_pcd_struct_dtype(fields, eff_sizes, eff_types, eff_counts)
        raw = f.read(n_points * struct_dt.itemsize)
        actual_pts = min(n_points, len(raw) // struct_dt.itemsize)
        if actual_pts == 0:
            return {}
        arr = np.frombuffer(raw[: actual_pts * struct_dt.itemsize], dtype=struct_dt)
        return {name: arr[name] for name in fields}

    if data_mode == "binary_compressed":
        hdr = f.read(8)
        if len(hdr) < 8:
            return {}
        comp_sz, uncomp_sz = struct.unpack("<II", hdr)
        raw = _lzf_decompress(f.read(comp_sz), uncomp_sz)
        cols: dict[str, np.ndarray] = {}
        offset = 0
        for name, sz, tp, cnt in zip(fields, eff_sizes, eff_types, eff_counts):
            np_t = _PCD_TYPE_MAP.get((tp.upper(), int(sz)))
            if np_t is None:
                raise ValueError(f"Unsupported PCD field '{name}' with TYPE={tp!r}, SIZE={sz}")
            n_vals = n_points * int(cnt)
            arr_col = np.frombuffer(raw, dtype=np_t, count=n_vals, offset=offset)
            cols[name] = arr_col.reshape(n_points, int(cnt)) if int(cnt) > 1 else arr_col
            offset += n_vals * int(sz)
        return cols

    if data_mode == "ascii":
        n_cols = sum(eff_counts)
        arr = np.loadtxt(f, dtype=np.float32).reshape(-1, n_cols)
        cols = {}
        col_i = 0
        for name, cnt in zip(fields, eff_counts):
            c = int(cnt)
            cols[name] = arr[:, col_i] if c == 1 else arr[:, col_i : col_i + c]
            col_i += c
        return cols

    raise NotImplementedError(f"Unsupported PCD DATA mode '{data_mode}' in {path}")


def load_pcd_xyzi(path: Path) -> np.ndarray:
    """Read binary, binary_compressed, or ASCII .pcd file and return Nx4 float32 (x, y, z, intensity)."""
    with path.open("rb") as f:
        fields, sizes, types, counts, n_points, data_mode = _read_pcd_header(f)
        if n_points == 0:
            return np.empty((0, 4), dtype=np.float32)
        cols = _decode_pcd_payload(f, fields, sizes, types, counts, n_points, data_mode, path)

    if not cols:
        return np.empty((0, 4), dtype=np.float32)

    x = cols["x"].astype(np.float32, copy=False) if "x" in cols else cols[fields[0]].astype(np.float32)
    y = cols["y"].astype(np.float32, copy=False) if "y" in cols else cols[fields[1]].astype(np.float32)
    z = cols["z"].astype(np.float32, copy=False) if "z" in cols else cols[fields[2]].astype(np.float32)
    inten = (
        cols["intensity"].astype(np.float32, copy=False)
        if "intensity" in cols
        else np.ones(len(x), dtype=np.float32)
    )
    out = np.column_stack((x, y, z, inten)).astype(np.float32, copy=False)
    return out[np.isfinite(out).all(axis=1)]


def _unpack_rgb_float32(rgb_f32: np.ndarray) -> np.ndarray:
    """Unpack PCL float32 (0x00RRGGBB bits) into Nx3 uint8 RGB."""
    rgb_u32 = np.frombuffer(np.ascontiguousarray(rgb_f32, dtype="<f4").tobytes(), dtype="<u4")
    return np.column_stack(
        (
            ((rgb_u32 >> 16) & 0xFF).astype(np.uint8),
            ((rgb_u32 >> 8) & 0xFF).astype(np.uint8),
            (rgb_u32 & 0xFF).astype(np.uint8),
        )
    )


def load_labeled_pointcloud(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (xyz, intensity, label, rgb) from a labeled .pcd or binary .ply file."""
    ext = path.suffix.lower()
    if ext == ".pcd":
        with path.open("rb") as f:
            fields, sizes, types, counts, n_points, data_mode = _read_pcd_header(f)
            if n_points == 0:
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.uint32),
                    np.empty((0, 3), dtype=np.uint8),
                )
            cols = _decode_pcd_payload(f, fields, sizes, types, counts, n_points, data_mode, path)
        if not cols:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.uint32),
                np.empty((0, 3), dtype=np.uint8),
            )
        xyz = np.column_stack(
            (cols["x"].astype(np.float32), cols["y"].astype(np.float32), cols["z"].astype(np.float32))
        )
        inten = cols["intensity"].astype(np.float32) if "intensity" in cols else np.ones(len(xyz), dtype=np.float32)
        labels = cols["label"].astype(np.uint32) if "label" in cols else np.zeros(len(xyz), dtype=np.uint32)
        rgb = _unpack_rgb_float32(cols["rgb"]) if "rgb" in cols else np.full((len(xyz), 3), 255, dtype=np.uint8)
        return xyz, inten, labels, rgb

    if ext == ".ply":
        n_verts = 0
        with path.open("rb") as f:
            while True:
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex"):
                    n_verts = int(line.split()[2])
                elif line == "end_header":
                    break
            if n_verts == 0:
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.uint32),
                    np.empty((0, 3), dtype=np.uint8),
                )
            arr = np.frombuffer(
                f.read(n_verts * PointCloudStreamWriter._PLY_DTYPE.itemsize),
                dtype=PointCloudStreamWriter._PLY_DTYPE,
            )
        xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
        inten = arr["intensity"].astype(np.float32, copy=False)
        labels = arr["label"].astype(np.uint32, copy=False)
        rgb = np.column_stack((arr["red"], arr["green"], arr["blue"])).astype(np.uint8, copy=False)
        return xyz, inten, labels, rgb

    raise ValueError(f"Unsupported point cloud extension '{ext}'; use .pcd or .ply.")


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
