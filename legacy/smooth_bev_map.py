"""Create clean green drivable-area maps from the binary IPM output.

Default input:  gocart_bev/bev_road_binary.png
Default output: gocart_bev/bev_road_smooth_transparent.png
                gocart_bev/bev_road_smooth_black.png

The output is cosmetic: it smooths and colors the IPM mask without changing
camera calibration or pose estimates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    here = Path(__file__).resolve().parent
    default_dir = here / "gocart_bev"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=default_dir / "bev_road_binary.png")
    ap.add_argument("--out-dir", type=Path, default=default_dir)
    ap.add_argument("--green", default="#22C55E", help="drivable-area color as #RRGGBB")
    ap.add_argument("--close-kernel", type=int, default=15,
                    help="odd morphology kernel; bridges small mask gaps")
    ap.add_argument("--open-kernel", type=int, default=3,
                    help="odd morphology kernel; removes thin edge spurs")
    ap.add_argument("--edge-sigma", type=float, default=4.0,
                    help="Gaussian edge smoothing in map pixels")
    ap.add_argument("--resolution", type=float, default=0.05,
                    help="input map resolution in metres per pixel")
    args = ap.parse_args()

    if args.close_kernel < 1 or args.open_kernel < 1:
        ap.error("morphology kernels must be positive")
    if args.close_kernel % 2 == 0 or args.open_kernel % 2 == 0:
        ap.error("morphology kernels must be odd")
    if args.edge_sigma < 0:
        ap.error("edge sigma cannot be negative")
    color = args.green.lstrip("#")
    if len(color) != 6:
        ap.error("--green must be a six-digit #RRGGBB color")
    green_rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))

    mask = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"cannot read binary road map: {args.input}")
    road = (mask > 127).astype(np.uint8) * 255
    if args.close_kernel > 1:
        kernel = np.ones((args.close_kernel, args.close_kernel), np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel)
    if args.open_kernel > 1:
        kernel = np.ones((args.open_kernel, args.open_kernel), np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, kernel)

    if args.edge_sigma:
        alpha = cv2.GaussianBlur(road, (0, 0), sigmaX=args.edge_sigma,
                                 sigmaY=args.edge_sigma, borderType=cv2.BORDER_REPLICATE)
    else:
        alpha = road
    # A small cutoff keeps the outer edge clean while retaining anti-aliasing.
    alpha[alpha < 12] = 0

    h, w = road.shape
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    rgba[alpha > 0, :3] = green_rgb
    transparent_path = args.out_dir / "bev_road_smooth_transparent.png"
    cv2.imwrite(str(transparent_path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    black = rgba.copy()
    black[:, :, 3] = 255
    black[alpha == 0, :3] = 0
    black_path = args.out_dir / "bev_road_smooth_black.png"
    cv2.imwrite(str(black_path), cv2.cvtColor(black, cv2.COLOR_RGBA2BGRA))

    report = {
        "source": str(args.input),
        "width_px": int(w),
        "height_px": int(h),
        "resolution_m_per_px": args.resolution,
        "green_rgb": green_rgb,
        "close_kernel_px": args.close_kernel,
        "open_kernel_px": args.open_kernel,
        "edge_sigma_px": args.edge_sigma,
        "outputs": [transparent_path.name, black_path.name],
    }
    (args.out_dir / "bev_road_smoothing.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {transparent_path}")
    print(f"Wrote {black_path}")


if __name__ == "__main__":
    main()
