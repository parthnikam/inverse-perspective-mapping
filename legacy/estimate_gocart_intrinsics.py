"""Estimate left/right GoCart intrinsics with the local VGGT model.

Run in the VGGT conda environment, e.g.:
  python estimate_gocart_intrinsics.py --root ~/Downloads/GocartData

This records a robust multi-frame estimate, not a replacement for target-based
camera calibration. The model/checkpoint must be available in the local VGGT repo.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

VGGT_REPO = Path(__file__).resolve().parents[1] / "vggt"
sys.path.insert(0, str(VGGT_REPO))
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def read_sampled_frames(video: Path, count: int) -> tuple[list[np.ndarray], tuple[int, int]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(0, n - 1), count, dtype=int)
    frames = []
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames, size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "Downloads" / "GocartData")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "gocart_bev" / "camera_intrinsics_vggt.json")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=10)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("VGGT intrinsics inference requires CUDA in this script")
    checkpoint = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VGGT checkpoint not found: {checkpoint}")
    model = VGGT()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model = model.cuda().eval()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    results = {}
    image_size = None
    for side in ("left", "right"):
        frames, image_size = read_sampled_frames(args.root / "images" / f"{side}.mp4", args.samples)
        estimates = []
        for start in range(0, len(frames), args.batch_size):
            batch = frames[start : start + args.batch_size]
            with tempfile.TemporaryDirectory(prefix="gocart_vggt_k_") as tmp:
                paths = []
                for j, frame in enumerate(batch):
                    path = Path(tmp) / f"{j:04d}.jpg"
                    cv2.imwrite(str(path), frame)
                    paths.append(str(path))
                images = load_and_preprocess_images(paths).cuda()
                h_model, w_model = images.shape[-2:]
                with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                    aggregated, _ = model.aggregator(images[None])
                    pose = model.camera_head(aggregated)[-1]
                    _, intrinsic = pose_encoding_to_extri_intri(pose, images[None].shape[-2:])
                k = intrinsic[0].float().cpu().numpy()
                w, h = image_size
                estimates.extend(np.column_stack((
                    k[:, 0, 0] * w / w_model,
                    k[:, 1, 1] * h / h_model,
                    k[:, 0, 2] * w / w_model,
                    k[:, 1, 2] * h / h_model,
                )).tolist())
        values = np.asarray(estimates)
        med = np.median(values, axis=0)
        p10, p90 = np.percentile(values, [10, 90], axis=0)
        results[side] = {
            "fx": round(float(med[0]), 2), "fy": round(float(med[1]), 2),
            "cx": round(float(med[2]), 2), "cy": round(float(med[3]), 2),
            "fx_p10_p90": [round(float(x), 2) for x in (p10[0], p90[0])],
            "fy_p10_p90": [round(float(x), 2) for x in (p10[1], p90[1])],
            "sample_count": int(len(values)),
        }
        print(side, results[side])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "image_width": image_size[0], "image_height": image_size[1],
        "source": f"VGGT camera branch on {args.samples} uniformly sampled frames per original video, rescaled to source resolution.",
        "quality": "provisional_estimate_not_checkerboard_calibration",
        "cameras": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
