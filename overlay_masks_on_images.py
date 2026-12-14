#!/usr/bin/env python3
"""Overlay segmentation masks in green onto matching original camera frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DEFAULT_GREEN_BGR = (94, 197, 34)  # #22C55E in BGR


def _index_originals(original_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for p in sorted(original_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            by_name[p.name] = p
            by_stem.setdefault(p.stem, p)
    return by_name, by_stem


def _find_matching_original(mask_path: Path, by_name: dict[str, Path], by_stem: dict[str, Path]) -> Path | None:
    if mask_path.name in by_name:
        return by_name[mask_path.name]
    stem = mask_path.stem
    if stem in by_stem:
        return by_stem[stem]
    for suffix in ("_mask", "-mask"):
        if stem.endswith(suffix):
            trimmed = stem[: -len(suffix)]
            if trimmed in by_stem:
                return by_stem[trimmed]
    return None


def overlay_mask_green(
    image_bgr: np.ndarray,
    mask_gray: np.ndarray,
    *,
    threshold: int = 127,
    alpha: float = 0.45,
    draw_contour: bool = True,
) -> np.ndarray:
    """Cover masked pixels with translucent (or solid when alpha=1.0) green."""
    h, w = image_bgr.shape[:2]
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    active = mask_gray >= threshold
    out = image_bgr.copy()
    if np.any(active):
        green = np.array(DEFAULT_GREEN_BGR, dtype=np.float32)
        blended = (1.0 - alpha) * out[active].astype(np.float32) + alpha * green
        out[active] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        if draw_contour:
            contours, _ = cv2.findContours(active.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, (110, 255, 150), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, required=True, help="Directory containing mask images.")
    ap.add_argument("--original", type=Path, required=True, help="Directory containing original camera images.")
    ap.add_argument("--output", type=Path, required=True, help="Directory to save green-overlaid frames.")
    ap.add_argument("--threshold", type=int, default=127, help="Grayscale mask threshold (0-255, default: 127).")
    ap.add_argument("--alpha", type=float, default=0.45, help="Green overlay opacity (0.0-1.0, default: 0.45).")
    ap.add_argument("--no-contour", action="store_true", help="Disable green outline contour around the mask.")
    args = ap.parse_args()

    masks_dir = args.masks.expanduser().resolve()
    orig_dir = args.original.expanduser().resolve()
    out_dir = args.output.expanduser().resolve()

    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")
    if not orig_dir.is_dir():
        raise FileNotFoundError(f"Original images directory not found: {orig_dir}")
    if not (0.0 <= args.alpha <= 1.0):
        ap.error("--alpha must be between 0.0 and 1.0.")

    out_dir.mkdir(parents=True, exist_ok=True)
    by_name, by_stem = _index_originals(orig_dir)

    mask_files = sorted(p for p in masks_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not mask_files:
        raise FileNotFoundError(f"No mask images found in {masks_dir}")

    saved = 0
    missing = 0
    for idx, mask_path in enumerate(mask_files):
        orig_path = _find_matching_original(mask_path, by_name, by_stem)
        if orig_path is None:
            missing += 1
            print(f"[Warn] No matching original image for mask: {mask_path.name}")
            continue

        orig_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if orig_bgr is None or mask_gray is None:
            missing += 1
            print(f"[Warn] Could not read pair: {orig_path.name} / {mask_path.name}")
            continue

        overlaid = overlay_mask_green(
            orig_bgr,
            mask_gray,
            threshold=args.threshold,
            alpha=args.alpha,
            draw_contour=not args.no_contour,
        )
        out_path = out_dir / orig_path.name
        if not cv2.imwrite(str(out_path), overlaid):
            raise RuntimeError(f"Failed to write output image: {out_path}")
        saved += 1

        if (idx + 1) % 200 == 0:
            print(f"[Overlay] Processed {idx + 1}/{len(mask_files)} masks...")

    print(f"[Overlay] Done: saved {saved}/{len(mask_files)} overlaid frames to {out_dir} (skipped {missing}).")


if __name__ == "__main__":
    main()
