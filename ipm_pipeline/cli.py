"""Shared CLI argument builders and config assembly helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

from .geometry import VALID_CAM_CONVENTIONS
from .io import build_camera_config, infer_cam_convention_from_link
from .pipelines import CameraMaskInput, load_sensor_rig
from .types import SensorRig


def add_common_io_args(ap: argparse.ArgumentParser) -> None:
    """Attach required parent data directory and output directory options."""
    ap.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Parent dataset directory containing gps/, imu/, and lidar/ folders.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where output maps and metadata JSONs are saved.",
    )


def add_sensor_rig_args(ap: argparse.ArgumentParser) -> None:
    """Attach URDF / TF sensor transform options."""
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--urdf", type=Path, default=None, help="Path to the rover .urdf file.")
    src.add_argument(
        "--tf-dir",
        type=Path,
        default=None,
        help="Optional legacy tf/ directory containing tf.csv and tf_static.csv.",
    )
    ap.add_argument(
        "--camera-link",
        default=None,
        help="Shared URDF camera base link name (default: auto-detect, e.g. zedxone_camera_link).",
    )
    ap.add_argument(
        "--stereo-baseline",
        type=float,
        default=0.0,
        help="Stereo baseline (m) separating left (+b/2) and right (-b/2) cameras on the camera link.",
    )
    ap.add_argument("--base-height", type=float, default=None, help="Height of base_link above ground (m).")


def add_ipm_args(ap: argparse.ArgumentParser) -> None:
    """Attach multi-camera mask inputs, intrinsics/extrinsics, and IPM grid options."""
    ap.add_argument("--left-masks", type=Path, default=None, help="Directory of left camera road masks.")
    ap.add_argument("--right-masks", type=Path, default=None, help="Directory of right camera road masks.")
    ap.add_argument(
        "--camera",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Additional camera mask source in NAME=MASK_DIR form (repeatable).",
    )
    ap.add_argument(
        "--cam-convention",
        choices=VALID_CAM_CONVENTIONS,
        default=None,
        help="Camera link axis convention (auto-inferred from link name if omitted).",
    )

    ap.add_argument("--camera-info-dir", type=Path, default=None, help="Optional directory containing camera info YAML/JSON files.")
    ap.add_argument("--left-camera-info", type=Path, default=None, help="Optional intrinsics YAML/JSON for left camera.")
    ap.add_argument("--right-camera-info", type=Path, default=None, help="Optional intrinsics YAML/JSON for right camera.")

    ap.add_argument("--fx", type=float, default=None, help="Shared override for camera fx (px).")
    ap.add_argument("--fy", type=float, default=None, help="Shared override for camera fy (px).")
    ap.add_argument("--cx", type=float, default=None, help="Shared override for camera cx (px).")
    ap.add_argument("--cy", type=float, default=None, help="Shared override for camera cy (px).")
    for side in ("left", "right"):
        ap.add_argument(f"--{side}-fx", type=float, default=None, help=f"Override {side} camera fx (px).")
        ap.add_argument(f"--{side}-fy", type=float, default=None, help=f"Override {side} camera fy (px).")
        ap.add_argument(f"--{side}-cx", type=float, default=None, help=f"Override {side} camera cx (px).")
        ap.add_argument(f"--{side}-cy", type=float, default=None, help=f"Override {side} camera cy (px).")

    ap.add_argument(
        "--cam-height",
        type=float,
        default=None,
        help="Override camera height above ground (m) for all cameras (otherwise derived from URDF).",
    )
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="Additional camera pitch down (deg).")
    ap.add_argument("--cam-yaw", type=float, default=0.0, help="Additional camera yaw left (deg).")
    ap.add_argument("--cam-roll", type=float, default=0.0, help="Additional camera roll (deg).")

    ap.add_argument("--resolution", type=float, default=0.05, help="IPM output map resolution in meters/pixel.")
    ap.add_argument("--fwd-min", type=float, default=1.8, help="Minimum forward IPM range (m).")
    ap.add_argument("--fwd-max", type=float, default=13.5, help="Maximum forward IPM range (m).")
    ap.add_argument("--lat", type=float, default=11.0, help="Lateral half-width of IPM projection (m).")
    ap.add_argument("--prob-threshold", type=float, default=0.50, help="Road probability threshold (0-1).")
    ap.add_argument("--min-mask-frac", type=float, default=0.12, help="Skip blank/failed masks below this road ratio.")
    ap.add_argument("--close-m", type=float, default=0.25, help="Morphological close kernel diameter (m).")
    ap.add_argument(
        "--bridge-unseen-m",
        type=float,
        default=1.6,
        help="Bridge unseen inter-frame blind wedges (m) without crossing observed non-road pixels (0 disables).",
    )
    ap.add_argument("--edge-sigma", type=float, default=0.0, help="Optional edge blur sigma (px; 0 = crisp edges).")
    ap.add_argument("--max-gsd", type=float, default=0.25, help="Max ground meters/image-pixel cutoff (rejects grazing spikes; 0 disables).")
    ap.add_argument("--no-lidar-height", action="store_true", help="Do not refine camera height using LiDAR ground plane.")
    ap.add_argument(
        "--no-extrinsic-calib",
        action="store_true",
        help="Do not refine camera yaw/pitch/roll from LiDAR-to-image edge alignment.",
    )
    ap.add_argument(
        "--no-lidar-normal",
        action="store_true",
        help="Do not ray-cast onto local LiDAR normal ground planes (use flat horizontal plane instead).",
    )
    ap.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed mask frames per camera.")


def add_lidar_args(ap: argparse.ArgumentParser) -> None:
    """Attach LiDAR top-down mapping CLI options."""
    ap.add_argument("--lidar-dir", type=Path, default=None, help="Optional LiDAR folder (defaults to <data-dir>/lidar).")
    ap.add_argument("--lidar-resolution", type=float, default=0.05, help="LiDAR raster resolution (m/px).")
    ap.add_argument("--min-range", type=float, default=1.5, help="Ignore LiDAR returns closer than this (m).")
    ap.add_argument("--max-range", type=float, default=35.0, help="Ignore LiDAR returns farther than this (m).")
    ap.add_argument("--stride", type=int, default=1, help="Process every N-th LiDAR scan.")
    ap.add_argument("--max-scans", type=int, default=None, help="Optional cap on processed LiDAR scans.")


def add_csf_ransac_args(ap: argparse.ArgumentParser) -> None:
    """Attach Inverted Cloth Simulation (CSF) + Tiled RANSAC ground segmentation CLI options."""
    ap.add_argument("--cloth-resolution", type=float, default=0.5, help="Inverted cloth grid spacing (m).")
    ap.add_argument("--cloth-threshold", type=float, default=0.15, help="Max |Z - cloth| distance (m) for CSF ground.")
    ap.add_argument("--cloth-iterations", type=int, default=200, help="Max iterations for Inverted Cloth Simulation.")
    ap.add_argument("--cloth-rigidness", type=int, default=3, help="Cloth rigidness / spring relaxation substeps per step.")
    ap.add_argument("--ransac-tile-size", type=float, default=18.0, help="Spatial tile size (m) for local RANSAC ground planes.")
    ap.add_argument("--ransac-distance", type=float, default=0.06, help="Point-to-plane inlier distance (m) for RANSAC.")
    ap.add_argument("--ransac-iterations", type=int, default=250, help="RANSAC plane hypotheses per tile.")
    ap.add_argument(
        "--min-normal-z",
        type=float,
        default=0.85,
        help="Minimum Z component of unit ground plane normal (rejects vertical walls).",
    )


def _parse_kv_pairs(items: list[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE for {flag}, got: {item!r}")
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise ValueError(f"Empty key or value in {flag}: {item!r}")
        out[k] = v
    return out


def collect_camera_mask_dirs(args: argparse.Namespace) -> dict[str, Path]:
    """Collect configured {camera_name: mask_dir} mapping from CLI arguments."""
    mask_dirs: dict[str, Path] = {}
    if getattr(args, "left_masks", None) is not None:
        mask_dirs["left"] = args.left_masks.expanduser().resolve()
    if getattr(args, "right_masks", None) is not None:
        mask_dirs["right"] = args.right_masks.expanduser().resolve()
    for name, raw_dir in _parse_kv_pairs(getattr(args, "camera", []), "--camera").items():
        mask_dirs[name] = Path(raw_dir).expanduser().resolve()
    if not mask_dirs:
        raise ValueError("Provide at least one camera mask directory via --left-masks, --right-masks, or --camera NAME=DIR.")
    return mask_dirs


def resolve_rig_from_args(
    args: argparse.Namespace,
    camera_names: tuple[str, ...],
    *,
    require_lidar: bool = True,
) -> SensorRig:
    """Resolve a SensorRig from URDF or TF CLI flags."""
    return load_sensor_rig(
        urdf_path=args.urdf.expanduser().resolve() if args.urdf is not None else None,
        tf_dir=args.tf_dir.expanduser().resolve() if args.tf_dir is not None else None,
        camera_names=camera_names,
        camera_link=args.camera_link,
        stereo_baseline_m=args.stereo_baseline,
        base_height_m=args.base_height,
        require_lidar=require_lidar,
    )


def resolve_camera_inputs_from_args(
    args: argparse.Namespace,
    rig: SensorRig,
    mask_dirs: dict[str, Path],
) -> list[CameraMaskInput]:
    """Assemble CameraMaskInput objects for every requested camera."""
    data_dir = args.data_dir.expanduser().resolve()
    cam_info_dir = args.camera_info_dir.expanduser().resolve() if args.camera_info_dir else (data_dir / "camera_info")
    if not cam_info_dir.is_dir():
        cam_info_dir = None

    inputs: list[CameraMaskInput] = []
    for cam_name, mask_dir in mask_dirs.items():
        link_name = rig.camera_links.get(cam_name, cam_name)
        convention = infer_cam_convention_from_link(link_name, args.cam_convention)

        cam_info_path = getattr(args, f"{cam_name}_camera_info", None)
        if cam_info_path is not None:
            cam_info_path = cam_info_path.expanduser().resolve()

        fx = getattr(args, f"{cam_name}_fx", None)
        fy = getattr(args, f"{cam_name}_fy", None)
        cx = getattr(args, f"{cam_name}_cx", None)
        cy = getattr(args, f"{cam_name}_cy", None)

        cfg = build_camera_config(
            camera_name=cam_name,
            rig=rig,
            mask_dir=mask_dir,
            camera_info_path=cam_info_path,
            camera_info_dir=cam_info_dir,
            data_dir=data_dir,
            frame_convention=convention,
            fx=fx if fx is not None else args.fx,
            fy=fy if fy is not None else args.fy,
            cx=cx if cx is not None else args.cx,
            cy=cy if cy is not None else args.cy,
            cam_height=args.cam_height,
            cam_pitch=args.cam_pitch,
            cam_yaw=args.cam_yaw,
            cam_roll=args.cam_roll,
        )
        inputs.append(CameraMaskInput(name=cam_name, mask_dir=mask_dir, config=cfg))
    return inputs
