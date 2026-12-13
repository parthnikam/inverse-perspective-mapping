"""Camera intrinsics loading (YAML / JSON) and CameraConfig assembly."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..types import CameraConfig, CameraExtrinsics, CameraIntrinsics, SensorRig
from .datasets import infer_image_dimensions


def _parse_yaml_fallback(text: str) -> dict:
    """Minimal fallback parser for ROS camera_info YAML when PyYAML is unavailable."""
    out: dict = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" in raw and not raw.startswith(" "):
            key, val = raw.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val:
                if re.fullmatch(r"-?\d+", val):
                    out[key] = int(val)
                elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", val):
                    out[key] = float(val)
                else:
                    out[key] = val
                i += 1
            else:
                # Nested block (e.g. camera_matrix / projection_matrix)
                sub: dict = {}
                i += 1
                while i < len(lines):
                    sub_raw = lines[i]
                    if sub_raw.strip() and not sub_raw.startswith(" "):
                        break
                    sub_s = sub_raw.strip()
                    if sub_s.startswith("data:"):
                        _, inline = sub_s.split(":", 1)
                        inline = inline.strip()
                        if inline.startswith("[") and inline.endswith("]"):
                            sub["data"] = [float(x) for x in inline[1:-1].split(",") if x.strip()]
                            i += 1
                        else:
                            arr: list[float] = []
                            i += 1
                            while i < len(lines) and lines[i].strip().startswith("- "):
                                arr.append(float(lines[i].strip()[2:].strip()))
                                i += 1
                            sub["data"] = arr
                        continue
                    elif ":" in sub_s:
                        sk, sv = sub_s.split(":", 1)
                        sv = sv.strip()
                        if re.fullmatch(r"-?\d+", sv):
                            sub[sk.strip()] = int(sv)
                        elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", sv):
                            sub[sk.strip()] = float(sv)
                        else:
                            sub[sk.strip()] = sv
                    i += 1
                out[key] = sub
            continue
        i += 1
    return out


def _load_structured_file(path: Path) -> dict:
    """Load a camera intrinsics file from YAML (.yaml/.yml) or JSON (.json)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(text)
            return loaded if isinstance(loaded, dict) else {}
        except ImportError:
            return _parse_yaml_fallback(text)
    return json.loads(text)


def _extract_intrinsics_from_dict(
    data: dict,
    camera_name: str,
    width: int,
    height: int,
) -> tuple[int, int, float, float, float, float]:
    """Extract (width, height, fx, fy, cx, cy) from ROS YAML, ROS JSON, or VGGT JSON."""
    width = int(data.get("width") or data.get("image_width") or width)
    height = int(data.get("height") or data.get("image_height") or height)

    # ROS camera_info YAML: camera_matrix.data (3x3) or projection_matrix.data (3x4)
    cam_mat = data.get("camera_matrix")
    if isinstance(cam_mat, dict):
        d = cam_mat.get("data", [])
        if len(d) >= 9 and float(d[0]) > 0.0 and float(d[4]) > 0.0:
            return width, height, float(d[0]), float(d[4]), float(d[2]), float(d[5])

    proj_mat = data.get("projection_matrix")
    if isinstance(proj_mat, dict):
        d = proj_mat.get("data", [])
        if len(d) >= 12 and float(d[0]) > 0.0 and float(d[5]) > 0.0:
            return width, height, float(d[0]), float(d[5]), float(d[2]), float(d[6])

    # VGGT multi-camera JSON: {"cameras": {"left": {"fx": ...}, "right": ...}}
    cameras_map = data.get("cameras")
    if isinstance(cameras_map, dict):
        entry = cameras_map.get(camera_name) or cameras_map.get("front")
        if isinstance(entry, dict) and float(entry.get("fx", 0.0)) > 0.0:
            return (
                width,
                height,
                float(entry["fx"]),
                float(entry["fy"]),
                float(entry.get("cx", width * 0.5)),
                float(entry.get("cy", height * 0.5)),
            )

    # ROS JSON: {"K": [...]}
    k = data.get("K") or data.get("k") or []
    if len(k) >= 9 and float(k[0]) > 0.0 and float(k[4]) > 0.0:
        return width, height, float(k[0]), float(k[4]), float(k[2]), float(k[5])

    # Flat dict: {"fx": ..., "fy": ..., "cx": ..., "cy": ...}
    if float(data.get("fx", 0.0)) > 0.0 and float(data.get("fy", 0.0)) > 0.0:
        return (
            width,
            height,
            float(data["fx"]),
            float(data["fy"]),
            float(data.get("cx", width * 0.5)),
            float(data.get("cy", height * 0.5)),
        )

    return width, height, 0.0, 0.0, 0.0, 0.0


def resolve_camera_intrinsics(
    camera_name: str,
    mask_dir: Path | None = None,
    camera_info_path: Path | None = None,
    camera_info_dir: Path | None = None,
    data_dir: Path | None = None,
    *,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
) -> CameraIntrinsics:
    """Resolve pinhole intrinsics for a named camera from YAML/JSON, auto-discovery, or fallback."""
    width, height = infer_image_dimensions(mask_dir) if mask_dir is not None else (1920, 1080)

    k_fx = k_fy = k_cx = k_cy = 0.0
    candidate_paths: list[Path] = []
    if camera_info_path is not None:
        if not camera_info_path.is_file():
            raise FileNotFoundError(f"Camera info file not found for '{camera_name}': {camera_info_path}")
        candidate_paths.append(camera_info_path)
    else:
        if mask_dir is not None:
            for fname in ("camera_info.yaml", "camera_info.yml", "calibration.yaml", "calibration.json"):
                for base in (mask_dir, mask_dir.parent):
                    p = base / fname
                    if p.is_file():
                        candidate_paths.append(p)
        if data_dir is not None:
            for sub in (f"zed_{camera_name}", camera_name, f"camera_{camera_name}", f"cam_{camera_name}"):
                for fname in ("camera_info.yaml", "camera_info.yml", "camera_info.json", "calibration.yaml"):
                    p = data_dir / sub / fname
                    if p.is_file():
                        candidate_paths.append(p)
        if camera_info_dir is not None and camera_info_dir.is_dir():
            for fname in (
                f"{camera_name}.yaml",
                f"{camera_name}.yml",
                f"{camera_name}.json",
                f"camera_info_{camera_name}.yaml",
                f"calibration_{camera_name}.yaml",
                f"calibration_{camera_name}.json",
                f"{camera_name}_calibration.json",
                "camera_info.yaml",
                "calibration.yaml",
                "calibration.json",
                "intrinsics_vggt.json",
            ):
                p = camera_info_dir / fname
                if p.is_file():
                    candidate_paths.append(p)

    for cand in candidate_paths:
        data = _load_structured_file(cand)
        width, height, c_fx, c_fy, c_cx, c_cy = _extract_intrinsics_from_dict(data, camera_name, width, height)
        if c_fx > 0.0 and c_fy > 0.0:
            k_fx, k_fy, k_cx, k_cy = c_fx, c_fy, c_cx, c_cy
            break

    if k_fx == 0.0 or k_fy == 0.0:
        # Calibrated multi-frame 16:9 fallback scaled to target image size
        k_fx = 1549.54 * (width / 1920.0)
        k_fy = 1536.92 * (height / 1080.0)
        k_cx = width * 0.5
        k_cy = height * 0.5

    final_fx = float(fx) if fx is not None else k_fx
    final_fy = float(fy) if fy is not None else k_fy
    final_cx = float(cx) if cx is not None else (k_cx if k_cx > 0.0 else width * 0.5)
    final_cy = float(cy) if cy is not None else (k_cy if k_cy > 0.0 else height * 0.5)

    return CameraIntrinsics(
        width=width,
        height=height,
        fx=final_fx,
        fy=final_fy,
        cx=final_cx,
        cy=final_cy,
    )


def build_camera_config(
    camera_name: str,
    rig: SensorRig,
    mask_dir: Path | None = None,
    camera_info_path: Path | None = None,
    camera_info_dir: Path | None = None,
    data_dir: Path | None = None,
    *,
    frame_convention: str = "ros",
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    cam_height: float | None = None,
    cam_pitch: float = 0.0,
    cam_yaw: float = 0.0,
    cam_roll: float = 0.0,
) -> CameraConfig:
    """Build a complete CameraConfig by combining SensorRig extrinsics and resolved intrinsics."""
    if camera_name not in rig.camera_transforms:
        raise KeyError(
            f"Camera '{camera_name}' not found in SensorRig. Available: {list(rig.camera_transforms.keys())}"
        )

    intrinsics = resolve_camera_intrinsics(
        camera_name=camera_name,
        mask_dir=mask_dir,
        camera_info_path=camera_info_path,
        camera_info_dir=camera_info_dir,
        data_dir=data_dir,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )
    height_m = float(cam_height) if cam_height is not None else rig.camera_heights[camera_name]
    extrinsics = CameraExtrinsics.from_transforms(
        T_base_cam=rig.camera_transforms[camera_name],
        T_base_gps=rig.T_base_gps,
        height_above_ground=height_m,
        frame_convention=frame_convention,
        pitch_deg=cam_pitch,
        yaw_deg=cam_yaw,
        roll_deg=cam_roll,
    )
    return CameraConfig(name=camera_name, intrinsics=intrinsics, extrinsics=extrinsics)
