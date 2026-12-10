"""Make a smooth, uniform-green rendering of the measured IPM road area.

Unlike a centerline renderer, this uses the road probability layer directly,
so the mapped road width is retained. Closing only bridges nearby gaps; it
cannot reconstruct geometry outside the source map's pose coverage.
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
    ap.add_argument("--input", type=Path, default=default_dir / "bev_road_probability.png")
    ap.add_argument("--out-dir", type=Path, default=default_dir)
    ap.add_argument("--threshold", type=int, default=140,
                    help="minimum road probability (0-255) retained as drivable area")
    ap.add_argument("--close-kernel", type=int, default=151,
                    help="odd close kernel; bridges nearby missing observations")
    ap.add_argument("--padding", type=int, default=150,
                    help="black margin around the map in source pixels")
    ap.add_argument("--edge-sigma", type=float, default=7.0,
                    help="Gaussian smoothing in source pixels")
    ap.add_argument("--alpha-cutoff", type=int, default=90,
                    help="remove low-alpha edge fringe after smoothing")
    ap.add_argument("--resolution", type=float, default=0.05,
                    help="source map resolution in metres per pixel")
    ap.add_argument("--green", default="#22C55E", help="road color as #RRGGBB")
    args = ap.parse_args()

    if not 0 <= args.threshold <= 255 or not 0 <= args.alpha_cutoff <= 255:
        ap.error("thresholds must be between 0 and 255")
    if args.close_kernel < 1 or args.close_kernel % 2 == 0:
        ap.error("close kernel must be a positive odd number")
    if args.padding < 0 or args.edge_sigma < 0 or args.resolution <= 0:
        ap.error("padding must be nonnegative, sigma nonnegative, resolution positive")
    color = args.green.lstrip("#")
    if len(color) != 6:
        ap.error("--green must be a six-digit #RRGGBB color")
    green_rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))

    probability = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if probability is None:
        raise FileNotFoundError(f"cannot read road probability map: {args.input}")
    road = (probability >= args.threshold).astype(np.uint8) * 255
    p = args.padding
    road = cv2.copyMakeBorder(road, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    if args.close_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (args.close_kernel, args.close_kernel)
        )
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, kernel)
    if args.edge_sigma:
        alpha = cv2.GaussianBlur(road, (0, 0), args.edge_sigma,
                                 borderType=cv2.BORDER_REPLICATE)
    else:
        alpha = road
    alpha[alpha < args.alpha_cutoff] = 0

    h, w = alpha.shape
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    rgba[alpha > 0, :3] = green_rgb
    opaque = rgba.copy()
    opaque[:, :, 3] = 255
    opaque[alpha == 0, :3] = 0

    transparent_path = args.out_dir / "bev_track_stylized_transparent.png"
    black_path = args.out_dir / "bev_track_stylized_black.png"
    cv2.imwrite(str(transparent_path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    cv2.imwrite(str(black_path), cv2.cvtColor(opaque, cv2.COLOR_RGBA2BGRA))
    report = {
        "source": str(args.input),
        "width_px": int(w), "height_px": int(h),
        "source_resolution_m_per_px": args.resolution,
        "probability_threshold": args.threshold,
        "close_kernel_px": args.close_kernel,
        "gap_bridge_scale_m": round(args.close_kernel * args.resolution, 3),
        "padding_px": p,
        "edge_sigma_px": args.edge_sigma,
        "alpha_cutoff": args.alpha_cutoff,
        "green_rgb": green_rgb,
        "preserves_source_road_width": True,
        "outputs": [transparent_path.name, black_path.name],
    }
    (args.out_dir / "bev_track_stylized.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {transparent_path}")
    print(f"Wrote {black_path}")
    print(f"Preserved probability-map width; bridge scale about "
          f"{args.close_kernel * args.resolution:.2f} m.")


if __name__ == "__main__":
    main()
