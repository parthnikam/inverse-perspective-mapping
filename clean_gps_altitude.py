#!/usr/bin/env python3
"""Clean square-wave spikes and sudden jumps from GPS altitude while keeping lat/lon untouched."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np

from ipm_pipeline.fusion import gaussian_smooth_1d
from ipm_pipeline.io.datasets import _parse_row_timestamp_s, _resolve_timestamp_indices, find_sensor_csv


def clean_altitude_series(
    timestamps_s: np.ndarray,
    altitude_m: np.ndarray,
    *,
    window_s: float = 25.0,
    threshold_m: float = 0.50,
    n_sigma: float = 3.5,
    max_step_m: float = 0.45,
    max_vert_speed: float = 1.5,
    smooth_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove square-wave plateaus and abrupt spikes in GPS altitude.

    Returns (cleaned_altitude_m, outlier_mask) in the original row order.
    """
    n = len(altitude_m)
    if n < 3:
        return altitude_m.astype(np.float64, copy=True), np.zeros(n, dtype=bool)

    order = np.argsort(timestamps_s, kind="mergesort")
    ts = np.asarray(timestamps_s, dtype=np.float64)[order]
    ys = np.asarray(altitude_m, dtype=np.float64)[order]

    # 1) Split at abrupt step jumps to isolate square-wave plateaus from the smooth terrain chain
    dt = np.maximum(np.diff(ts), 1e-3)
    d_alt = np.abs(np.diff(ys))
    step_limit = np.maximum(max_step_m, max_vert_speed * dt)
    breaks = np.flatnonzero(d_alt > step_limit) + 1
    seg_bounds = np.concatenate(([0], breaks, [n]))

    outliers = np.zeros(n, dtype=bool)
    n_segs = len(seg_bounds) - 1
    if n_segs > 1:
        seg_lens = [int(seg_bounds[s + 1] - seg_bounds[s]) for s in range(n_segs)]
        cand_seeds = sorted(range(n_segs), key=lambda s: seg_lens[s], reverse=True)[:10]
        best_chain: set[int] = set()
        best_pts = -1

        for seed in cand_seeds:
            chain = {seed}
            changed = True
            while changed:
                changed = False
                k_mask = np.zeros(n, dtype=bool)
                for s in chain:
                    k_mask[seg_bounds[s] : seg_bounds[s + 1]] = True
                k_idx = np.flatnonzero(k_mask)

                for s in range(n_segs):
                    if s in chain:
                        continue
                    a, b = seg_bounds[s], seg_bounds[s + 1]
                    t_a = float(ts[a])
                    t_b = float(ts[b - 1])
                    y_a = float(np.median(ys[a : min(b, a + 5)]))
                    y_b = float(np.median(ys[max(a, b - 5) : b]))

                    left_k = k_idx[k_idx < a]
                    right_k = k_idx[k_idx >= b]
                    ok = True
                    if len(left_k) > 0 and len(right_k) > 0:
                        il, ir = int(left_k[-1]), int(right_k[0])
                        y_exp = np.interp([t_a, t_b], [ts[il], ts[ir]], [ys[il], ys[ir]])
                        if abs(y_a - y_exp[0]) > threshold_m or abs(y_b - y_exp[1]) > threshold_m:
                            ok = False
                    elif len(left_k) > 0:
                        il = int(left_k[-1])
                        if abs(y_a - ys[il]) > max(threshold_m, max_step_m + 0.25 * abs(t_a - ts[il])):
                            ok = False
                    elif len(right_k) > 0:
                        ir = int(right_k[0])
                        if abs(y_b - ys[ir]) > max(threshold_m, max_step_m + 0.25 * abs(ts[ir] - t_b)):
                            ok = False

                    if ok:
                        chain.add(s)
                        changed = True

            pts_count = sum(seg_lens[s] for s in chain)
            if pts_count > best_pts:
                best_pts = pts_count
                best_chain = chain

        for s in range(n_segs):
            if s not in best_chain:
                outliers[seg_bounds[s] : seg_bounds[s + 1]] = True

    # 2) Wide time-window Hampel pass on surviving points to catch gradual/noisy spikes
    good_idx = np.flatnonzero(~outliers)
    if len(good_idx) >= 3:
        t_g = ts[good_idx]
        y_g = ys[good_idx]
        half_w = 0.5 * window_s
        med = np.empty(len(y_g), dtype=np.float64)
        lo = hi = 0
        for i, ti in enumerate(t_g):
            while lo < len(t_g) and t_g[lo] < ti - half_w:
                lo += 1
            while hi < len(t_g) and t_g[hi] <= ti + half_w:
                hi += 1
            med[i] = np.median(y_g[lo:hi])

        resid = np.abs(y_g - med)
        sigma = 1.4826 * float(np.median(resid))
        eff_thresh = max(threshold_m, n_sigma * sigma)
        outliers[good_idx[resid > eff_thresh]] = True

    # 3) Interpolate across all flagged spikes / square waves
    good_idx = np.flatnonzero(~outliers)
    if len(good_idx) >= 2:
        cleaned_s = np.interp(ts, ts[good_idx], ys[good_idx])
    elif len(good_idx) == 1:
        cleaned_s = np.full(n, ys[good_idx[0]], dtype=np.float64)
    else:
        cleaned_s = ys.copy()

    if smooth_s > 0.0 and len(ts) >= 3:
        dt_med = float(np.median(np.maximum(np.diff(ts), 1e-3)))
        cleaned_s = gaussian_smooth_1d(cleaned_s, smooth_s / dt_med)

    out = np.empty(n, dtype=np.float64)
    out[order] = cleaned_s
    out_mask = np.empty(n, dtype=bool)
    out_mask[order] = outliers
    return out, out_mask


def clean_gps_csv(
    input_csv: Path,
    output_csv: Path,
    *,
    window_s: float = 25.0,
    threshold_m: float = 0.50,
    n_sigma: float = 3.5,
    max_step_m: float = 0.45,
    max_vert_speed: float = 1.5,
    smooth_s: float = 0.0,
    precision: int = 4,
) -> dict:
    """Clean the altitude column of a GPS CSV while preserving all other columns verbatim."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"GPS CSV not found: {input_csv}")

    with input_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        raise RuntimeError(f"GPS CSV is empty: {input_csv}")

    header = rows[0]
    col = {name.strip(): idx for idx, name in enumerate(header)}
    if "altitude" not in col:
        raise KeyError(f"GPS CSV has no 'altitude' column: {header}")
    i_alt = col["altitude"]
    ts_mode, ts_idx = _resolve_timestamp_indices(header)

    valid_row_indices: list[int] = []
    ts_list: list[float] = []
    alt_list: list[float] = []
    for r_idx in range(1, len(rows)):
        row = rows[r_idx]
        if not row:
            continue
        try:
            t_val = _parse_row_timestamp_s(row, ts_mode, ts_idx)
            alt_val = float(row[i_alt])
        except (ValueError, IndexError):
            continue
        if math.isfinite(t_val) and math.isfinite(alt_val):
            valid_row_indices.append(r_idx)
            ts_list.append(t_val)
            alt_list.append(alt_val)

    if not valid_row_indices:
        raise RuntimeError(f"No finite GPS altitude entries found in {input_csv}")

    ts_arr = np.asarray(ts_list, dtype=np.float64)
    alt_arr = np.asarray(alt_list, dtype=np.float64)
    cleaned_alt, outlier_mask = clean_altitude_series(
        ts_arr,
        alt_arr,
        window_s=window_s,
        threshold_m=threshold_m,
        n_sigma=n_sigma,
        max_step_m=max_step_m,
        max_vert_speed=max_vert_speed,
        smooth_s=smooth_s,
    )

    fmt = f"{{:.{precision}f}}"
    for idx, r_idx in enumerate(valid_row_indices):
        if outlier_mask[idx] or smooth_s > 0.0:
            rows[r_idx][i_alt] = fmt.format(float(cleaned_alt[idx]))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    n_fixed = int(outlier_mask.sum())
    stats = {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "total_samples": len(valid_row_indices),
        "spikes_fixed": n_fixed,
        "raw_alt_min_m": round(float(alt_arr.min()), 4),
        "raw_alt_max_m": round(float(alt_arr.max()), 4),
        "cleaned_alt_min_m": round(float(cleaned_alt.min()), 4),
        "cleaned_alt_max_m": round(float(cleaned_alt.max()), 4),
    }
    print(
        f"[GPS Clean] {len(valid_row_indices)} samples, fixed {n_fixed} altitude spike/plateau samples | "
        f"alt range: [{stats['raw_alt_min_m']:.2f}, {stats['raw_alt_max_m']:.2f}] m -> "
        f"[{stats['cleaned_alt_min_m']:.2f}, {stats['cleaned_alt_max_m']:.2f}] m | saved: {output_csv}"
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", "--gps-csv", dest="input_csv", type=Path, default=None, help="Path to input GPS CSV file.")
    src.add_argument("--data-dir", type=Path, default=None, help="Dataset directory containing gps/data.csv or gps/gps.csv.")

    dst = ap.add_mutually_exclusive_group(required=True)
    dst.add_argument("--output", type=Path, default=None, help="Path to save the cleaned GPS CSV.")
    dst.add_argument("--in-place", action="store_true", help="Overwrite input GPS CSV in place (creates .bak backup by default).")

    ap.add_argument("--no-backup", action="store_true", help="Do not create a .bak copy when using --in-place.")
    ap.add_argument("--window-s", type=float, default=25.0, help="Rolling median window in seconds (default: 25.0).")
    ap.add_argument("--threshold", type=float, default=0.50, help="Max allowed altitude deviation from baseline in meters (default: 0.50).")
    ap.add_argument("--n-sigma", type=float, default=3.5, help="MAD outlier multiplier for noisy sections (default: 3.5).")
    ap.add_argument("--max-step", type=float, default=0.45, help="Abrupt step jump cutoff between consecutive samples in meters (default: 0.45).")
    ap.add_argument("--max-vert-speed", type=float, default=1.5, help="Max physical vertical climb rate in m/s (default: 1.5).")
    ap.add_argument("--smooth-s", type=float, default=0.0, help="Optional Gaussian smoothing sigma in seconds after despiking (default: 0.0).")
    ap.add_argument("--precision", type=int, default=4, help="Decimal places for cleaned altitude values (default: 4).")
    args = ap.parse_args()

    if args.input_csv is not None:
        in_csv = args.input_csv.expanduser().resolve()
    else:
        data_dir = args.data_dir.expanduser().resolve()
        in_csv = find_sensor_csv(data_dir / "gps", ("data.csv", "gps.csv"))

    if args.in_place:
        if not args.no_backup:
            bak_path = in_csv.with_suffix(in_csv.suffix + ".bak")
            shutil.copy2(in_csv, bak_path)
            print(f"[GPS Clean] Backup saved: {bak_path}")
        out_csv = in_csv
    else:
        assert args.output is not None
        out_csv = args.output.expanduser().resolve()

    clean_gps_csv(
        in_csv,
        out_csv,
        window_s=args.window_s,
        threshold_m=args.threshold,
        n_sigma=args.n_sigma,
        max_step_m=args.max_step,
        max_vert_speed=args.max_vert_speed,
        smooth_s=args.smooth_s,
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
