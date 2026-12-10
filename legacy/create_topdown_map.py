import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from pyproj import Proj, Transformer
import open3d as o3d


def load_gps_imu(gps_path: Path, imu_path: Path):
    # Load GPS data and rename columns to expected names
    gps_df = pd.read_csv(gps_path)
    gps_df = gps_df.rename(columns={
        'timestamp_ns': 'timestamp',
        'latitude': 'lat',
        'longitude': 'lon',
        'altitude': 'alt'
    })
    # Load IMU data. Original CSV contains quaternion orientation.
    imu_df = pd.read_csv(imu_path)
    # Rename timestamp column if needed (some files may already be 'timestamp_ns')
    if 'timestamp_ns' in imu_df.columns:
        imu_df = imu_df.rename(columns={'timestamp_ns': 'timestamp'})
    # Convert quaternion to Euler angles (degrees) for roll, pitch, yaw
    # Expected quaternion columns: orientation_x, orientation_y, orientation_z, orientation_w
    qx = imu_df['orientation_x'].astype(float)
    qy = imu_df['orientation_y'].astype(float)
    qz = imu_df['orientation_z'].astype(float)
    qw = imu_df['orientation_w'].astype(float)
    # Roll (x-axis rotation)
    t0 = +2.0 * (qw * qx + qy * qz)
    t1 = +1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.degrees(np.arctan2(t0, t1))
    # Pitch (y-axis rotation)
    t2 = +2.0 * (qw * qy - qz * qx)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch = np.degrees(np.arcsin(t2))
    # Yaw (z-axis rotation)
    t3 = +2.0 * (qw * qz + qx * qy)
    t4 = +1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.degrees(np.arctan2(t3, t4))
    # Add Euler columns to imu dataframe
    imu_df = imu_df.assign(roll=roll, pitch=pitch, yaw=yaw)
    # Merge on timestamp (nearest)
    df = pd.merge_asof(gps_df.sort_values('timestamp'),
                       imu_df.sort_values('timestamp'),
                       on='timestamp', direction='nearest')
    return df


def gps_to_enu(gps_df: pd.DataFrame, ref_lat=None, ref_lon=None, ref_alt=0):
    # Use pyproj to convert lat/lon/alt to ENU (meters) relative to first point if ref not given
    if ref_lat is None:
        ref_lat = gps_df.iloc[0]['lat']
    if ref_lon is None:
        ref_lon = gps_df.iloc[0]['lon']
    # Define transformer from WGS84 to local ENU
    proj_wgs84 = Proj('epsg:4326')
    proj_enu = Proj(proj='aeqd', lat_0=ref_lat, lon_0=ref_lon, datum='WGS84')
    transformer = Transformer.from_proj(proj_wgs84, proj_enu, always_xy=True)
    xs, ys = transformer.transform(gps_df['lon'].values, gps_df['lat'].values)
    gps_df['x'] = xs
    gps_df['y'] = ys
    gps_df['z'] = gps_df['alt'].values - ref_alt
    return gps_df


def euler_to_quaternion(roll, pitch, yaw):
    # Convert degrees to radians
    r = np.deg2rad(roll)
    p = np.deg2rad(pitch)
    y = np.deg2rad(yaw)
    cy = np.cos(y * 0.5)
    sy = np.sin(y * 0.5)
    cp = np.cos(p * 0.5)
    sp = np.sin(p * 0.5)
    cr = np.cos(r * 0.5)
    sr = np.sin(r * 0.5)
    q_w = cr * cp * cy + sr * sp * sy
    q_x = sr * cp * cy - cr * sp * sy
    q_y = cr * sp * cy + sr * cp * sy
    q_z = cr * cp * sy - sr * sp * cy
    return np.stack([q_w, q_x, q_y, q_z], axis=-1)


def pose_at_timestamp(df: pd.DataFrame, timestamp: float):
    # Interpolate pose for a given timestamp (linear for position, slerp for orientation not implemented – use nearest)
    row = df.iloc[(df['timestamp'] - timestamp).abs().argsort()][:1]
    pos = row[['x','y','z']].values[0]
    # euler_to_quaternion returns a 4‑element array; do not index the first element
    quat = euler_to_quaternion(row['roll'].values[0], row['pitch'].values[0], row['yaw'].values[0])
    return pos, quat


def transform_pointcloud(pcd: o3d.geometry.PointCloud, pos, quat):
    # Apply rotation then translation
    # Build rotation matrix from quaternion
    q_w, q_x, q_y, q_z = quat
    R = np.array([
        [1-2*(q_y**2+q_z**2), 2*(q_x*q_y - q_z*q_w), 2*(q_x*q_z + q_y*q_w)],
        [2*(q_x*q_y + q_z*q_w), 1-2*(q_x**2+q_z**2), 2*(q_y*q_z - q_x*q_w)],
        [2*(q_x*q_z - q_y*q_w), 2*(q_y*q_z + q_x*q_w), 1-2*(q_x**2+q_y**2)]
    ])
    points = np.asarray(pcd.points)
    points_world = (R @ points.T).T + pos
    pcd_world = o3d.geometry.PointCloud()
    pcd_world.points = o3d.utility.Vector3dVector(points_world)
    return pcd_world


def aggregate_lidar(lidar_dir: Path, pose_df: pd.DataFrame, voxel_size=0.1):
    all_points = []
    for pcd_file in sorted(lidar_dir.glob('*.pcd')):
        # Attempt to extract timestamp from filename (assume second part is nanosec epoch)
        try:
            ts_part = pcd_file.stem.split('_')[1]
            timestamp = int(ts_part) / 1e9  # convert to seconds
        except Exception:
            # fallback: skip file
            continue
        pos, quat = pose_at_timestamp(pose_df, timestamp)
        pcd = o3d.io.read_point_cloud(str(pcd_file))
        pcd_world = transform_pointcloud(pcd, pos, quat)
        all_points.append(np.asarray(pcd_world.points))
    if not all_points:
        raise RuntimeError('No LiDAR points were loaded')
    points = np.vstack(all_points)
    # Downsample via voxel grid for speed
    pcd_all = o3d.geometry.PointCloud()
    pcd_all.points = o3d.utility.Vector3dVector(points)
    pcd_down = pcd_all.voxel_down_sample(voxel_size)
    return np.asarray(pcd_down.points)


def rasterize_points(points: np.ndarray, resolution=0.1):
    # Create 2D histogram (X vs Y), ignoring Z.
    xs = points[:, 0]
    ys = points[:, 1]
    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()
    width = int(np.ceil((max_x - min_x) / resolution)) + 1
    height = int(np.ceil((max_y - min_y) / resolution)) + 1
    # shift coordinates to positive grid
    x_idx = ((xs - min_x) / resolution).astype(np.int32)
    y_idx = ((ys - min_y) / resolution).astype(np.int32)
    # Accumulate point density
    density = np.zeros((height, width), dtype=np.uint32)
    np.add.at(density, (y_idx, x_idx), 1)
    return density, min_x, min_y, resolution


def load_calibration(calib_path: Path):
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    # Support both legacy keys ('intrinsic', 'extrinsic') and typical ROS camera info keys ('K', 'R', 'P')
    if 'intrinsic' in calib and 'extrinsic' in calib:
        K = np.array(calib['intrinsic'])
        extr = np.array(calib['extrinsic'])
    else:
        # Intrinsic matrix K is provided as a flat list of 9 values
        K = np.array(calib.get('K', [0]*9)).reshape(3, 3)
        # Rotation matrix R (3x3) and translation t can be extracted from projection matrix P if available
        R = np.array(calib.get('R', [0]*9)).reshape(3, 3)
        P = np.array(calib.get('P', []))
        if P.size == 12:
            # P is 3x4 flattened row‑major
            P = P.reshape(3, 4)
            # The translation part (camera origin in vehicle frame) can be approximated as
            # t = (P[:,3] - K @ np.zeros((3,))) / K[:,0].mean()  # simplistic fallback
            t_cam = P[:, 3] / np.mean(K.diagonal()) if np.mean(K.diagonal()) != 0 else np.zeros(3)
        else:
            t_cam = np.zeros(3)
        # Use R if given, otherwise assume identity
        R_cam = R if R.size == 9 else np.eye(3)
        return K, R_cam, t_cam
    # Camera pose in vehicle frame (R_cam, t_cam)
    R_cam = extr[:3, :3]
    t_cam = extr[:3, 3]
    return K, R_cam, t_cam


def project_mask_to_world(mask_path: Path, K, R_cam, t_cam, pos, quat, resolution, min_x, min_y, img_scale=1.0):
    # Load binary mask (assumed single-channel where drivable road = 255)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    # Downscale if needed for speed
    if img_scale != 1.0:
        mask = cv2.resize(mask, (0,0), fx=img_scale, fy=img_scale, interpolation=cv2.INTER_NEAREST)
    # Find pixel coordinates
    ys, xs = np.where(mask > 127)
    # Convert to normalized camera coordinates
    fx = K[0,0]; fy = K[1,1]; cx = K[0,2]; cy = K[1,2]
    x_norm = (xs - cx) / fx
    y_norm = (ys - cy) / fy
    # Assume points lie on ground plane (z=0 in world). Compute direction vectors in camera frame.
    dirs_cam = np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=1)
    # Transform directions to vehicle frame
    dirs_veh = (R_cam @ dirs_cam.T).T
    # Transform to world frame (apply vehicle rotation)
    q_w, q_x, q_y, q_z = quat
    R_vehicle = np.array([
        [1-2*(q_y**2+q_z**2), 2*(q_x*q_y - q_z*q_w), 2*(q_x*q_z + q_y*q_w)],
        [2*(q_x*q_y + q_z*q_w), 1-2*(q_x**2+q_z**2), 2*(q_y*q_z - q_x*q_w)],
        [2*(q_x*q_z - q_y*q_w), 2*(q_y*q_z + q_x*q_w), 1-2*(q_x**2+q_y**2)]
    ])
    dirs_world = (R_vehicle @ dirs_veh.T).T
    # Intersect with ground plane (z=0). Ray: origin = vehicle position (pos), direction = dirs_world.
    # Solve for scale s where z=0: pos_z + s * dir_z = 0 => s = -pos_z / dir_z
    dir_z = dirs_world[:,2]
    eps = 1e-6
    valid = np.abs(dir_z) > eps
    s = -pos[2] / dir_z[valid]
    points_world = pos + (dirs_world[valid].T * s).T
    # Convert to raster indices
    x_idx = ((points_world[:,0] - min_x) / resolution).astype(np.int32)
    y_idx = ((points_world[:,1] - min_y) / resolution).astype(np.int32)
    return x_idx, y_idx


def overlay_masks_on_raster(raster, mask_dir: Path, K, R_cam, t_cam, pose_df, resolution, min_x, min_y):
    # Iterate over mask files, match timestamps similar to lidar filenames
    for mask_file in sorted(mask_dir.glob('*.jpg')):
        try:
            ts_part = mask_file.stem.split('_')[1]
            timestamp = int(ts_part) / 1e9
        except Exception:
            continue
        pos, quat = pose_at_timestamp(pose_df, timestamp)
        res = project_mask_to_world(mask_file, K, R_cam, t_cam, pos, quat, resolution, min_x, min_y)
        if res is None:
            continue
        x_idx, y_idx = res
        # Clip indices
        mask = (x_idx >=0) & (x_idx < raster.shape[1]) & (y_idx >=0) & (y_idx < raster.shape[0])
        raster[y_idx[mask], x_idx[mask]] = np.maximum(raster[y_idx[mask], x_idx[mask]], 255)
    return raster


def main(args):
    base_dir = Path(args.data_root)
    gps_path = base_dir / 'gps' / 'gps.csv'
    imu_path = base_dir / 'imu' / 'imu.csv'
    lidar_dir = base_dir / 'lidar'
    mask_dir = base_dir / 'camera_mask'
    calib_path = base_dir / 'camera_info' / 'calibration.json'
    out_png = Path(args.output)

    # Load pose data
    pose_df = load_gps_imu(gps_path, imu_path)
    pose_df = gps_to_enu(pose_df)

    # Aggregate LiDAR points
    print('Loading and transforming LiDAR point clouds...')
    points = aggregate_lidar(lidar_dir, pose_df)
    print(f'Aggregated {points.shape[0]} points')

    # Rasterize LiDAR density
    raster, min_x, min_y, resolution = rasterize_points(points, resolution=args.resolution)
    # Normalize for visualization
    raster_img = (raster / raster.max() * 255).astype(np.uint8)

    # Load calibration
    K, R_cam, t_cam = load_calibration(calib_path)
    # Check intrinsic matrix validity
    fx = K[0,0]
    fy = K[1,1]
    if fx == 0 or fy == 0:
        print('Warning: Camera intrinsics are missing or zero. Skipping mask overlay.')
        overlay = False
    else:
        overlay = True

    # Overlay drivable masks if possible
    if overlay:
        print('Overlaying camera masks...')
        raster_img = overlay_masks_on_raster(raster_img, mask_dir, K, R_cam, t_cam, pose_df, resolution, min_x, min_y)
    else:
        print('Mask overlay omitted due to invalid intrinsics.')

    # Save result
    plt.figure(figsize=(10,10))
    plt.imshow(raster_img, cmap='gray', origin='lower')
    plt.axis('off')
    plt.tight_layout(pad=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0)
    print(f'Composite top‑down map saved to {out_png}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create top‑down map with drivable‑road overlay')
    parser.add_argument('data_root', help='Root folder containing gps, imu, lidar, camera_mask, camera_info')
    parser.add_argument('--output', default='topdown_map.png', help='Output PNG file')
    parser.add_argument('--resolution', type=float, default=0.1, help='Meter per pixel in raster')
    args = parser.parse_args()
    main(args)
