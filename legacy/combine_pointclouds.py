
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def rotation_matrix_y(angle_degrees):
    """Rotation around Y axis."""
    angle = np.radians(angle_degrees)

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c,  0, s],
        [0,  1, 0],
        [-s, 0, c],
    ])


def combine_pcd_files(
    input_dir: Path,
    output_file: Path,
    tilt_degrees: float = 15.0,
    voxel_size: float = 0.0,
    recursive: bool = False,
):

    pattern = "**/*.pcd" if recursive else "*.pcd"

    pcd_files = sorted(input_dir.glob(pattern))

    # Avoid including the output itself if it already exists.
    pcd_files = [
        path for path in pcd_files
        if path.resolve() != output_file.resolve()
    ]

    if not pcd_files:
        raise RuntimeError(f"No PCD files found in {input_dir}")

    print(f"Found {len(pcd_files)} PCD files")
    print(f"Applying LiDAR tilt correction: {tilt_degrees} degrees")

    rotation = rotation_matrix_y(tilt_degrees)

    combined = o3d.geometry.PointCloud()
    total_points = 0

    for index, pcd_path in enumerate(pcd_files, start=1):

        print(f"\n[{index}/{len(pcd_files)}] Loading: {pcd_path.name}")

        cloud = o3d.io.read_point_cloud(str(pcd_path))

        if cloud.is_empty():
            print("  WARNING: Empty or unreadable PCD")
            continue

        point_count = len(cloud.points)
        total_points += point_count

        # Apply tilt correction around the cloud origin.
        cloud.rotate(
            rotation,
            center=(0.0, 0.0, 0.0),
        )

        combined += cloud

        print(f"  Added {point_count:,} points")

    if combined.is_empty():
        raise RuntimeError("No valid point clouds were loaded.")

    print(f"\nTotal points before filtering: {len(combined.points):,}")

    if voxel_size > 0:

        print(f"Applying voxel downsampling: {voxel_size} m")

        combined = combined.voxel_down_sample(voxel_size)

        print(f"Points after downsampling: {len(combined.points):,}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    success = o3d.io.write_point_cloud(
        str(output_file),
        combined,
        write_ascii=False,
        compressed=False,
    )

    if not success:
        raise RuntimeError(f"Failed to save {output_file}")

    print("\n========== COMPLETE ==========")
    print(f"Input files: {len(pcd_files)}")
    print(f"Original points: {total_points:,}")
    print(f"Final points: {len(combined.points):,}")
    print(f"Tilt correction: {tilt_degrees} degrees")
    print(f"Output: {output_file}")


def main():

    parser = argparse.ArgumentParser(
        description="Tilt-correct and merge multiple PCD files."
    )

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Folder containing PCD files",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PCD path",
    )

    parser.add_argument(
        "--tilt",
        type=float,
        default=15.0,
        help="LiDAR tilt correction in degrees (default: 15)",
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.0,
        help="Voxel downsampling size in meters. 0 disables it.",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively",
    )

    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()

    if not input_dir.is_dir():
        parser.error(f"Directory does not exist: {input_dir}")

    if args.voxel_size < 0:
        parser.error("--voxel-size cannot be negative")

    output_file = (
        args.output
        if args.output
        else input_dir / "combined.pcd"
    )

    output_file = output_file.expanduser().resolve()

    combine_pcd_files(
        input_dir=input_dir,
        output_file=output_file,
        tilt_degrees=args.tilt,
        voxel_size=args.voxel_size,
        recursive=args.recursive,
    )


if __name__ == "__main__":
    main()

