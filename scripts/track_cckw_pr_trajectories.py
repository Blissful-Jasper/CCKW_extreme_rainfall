"""Track precipitating CCKW trajectories from Kelvin-filtered precipitation.

This is a daily-data adaptation of the Baranowski et al. trajectory logic:
local positive filtered-precipitation maxima are connected eastward, then
track endpoints are trimmed with the unfiltered precipitation field.
"""

from __future__ import annotations

import argparse
import os
import site
import sys
from pathlib import Path

USER_SITE = site.getusersitepackages()
if USER_SITE in sys.path:
    sys.path.remove(USER_SITE)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
sys.modules["numexpr"] = None
sys.modules["bottleneck"] = None

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import find_peaks


PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
REPO_ROOT = Path("/work/mh1498/m301257")
DEFAULT_FILTERED_PR = (
    REPO_ROOT / "Kelvin_wave_response_warming_2026/processed_data/pr_kelvin_wave_cntl_1980_1993.nc"
)
DEFAULT_RAW_PR = (
    REPO_ROOT / "Kelvin_wave_response_warming_2026/processed_data_lat_30/2d_layers/pr_cntl/pr_2deg_interp.nc"
)
DEFAULT_OUT_DIR = PROJECT / "outputs/cckw_pr_tracks_cntl_1980"

M_PER_DEG_LON_EQUATOR = 111_320.0
SECONDS_PER_DAY = 86_400.0
MM_H_TO_MM_DAY = 24.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track CCKW rainfall trajectories from Kelvin-filtered and raw pr fields."
    )
    parser.add_argument("--filtered-pr", type=Path, default=DEFAULT_FILTERED_PR)
    parser.add_argument("--raw-pr", type=Path, default=DEFAULT_RAW_PR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--lat-min", type=float, default=-10.0)
    parser.add_argument("--lat-max", type=float, default=10.0)
    parser.add_argument("--lon-min", type=float, default=150.0)
    parser.add_argument("--lon-max", type=float, default=300.0)
    parser.add_argument("--filtered-var", default=None)
    parser.add_argument("--raw-var", default="pr")
    parser.add_argument(
        "--raw-scale",
        default="auto",
        choices=["auto", "none", "kg-m2-s-to-mm-day"],
        help="Scale raw pr before endpoint QC and plotting.",
    )
    parser.add_argument(
        "--threshold-mm-day",
        type=float,
        default=0.12 * MM_H_TO_MM_DAY,
        help="Filtered and raw pr threshold. 0.12 mm h-1 = 2.88 mm day-1.",
    )
    parser.add_argument("--min-speed-ms", type=float, default=8.0)
    parser.add_argument("--max-speed-ms", type=float, default=30.0)
    parser.add_argument("--target-speed-ms", type=float, default=14.0)
    parser.add_argument("--max-gap-days", type=float, default=2.0)
    parser.add_argument("--min-peak-distance-days", type=float, default=2.0)
    parser.add_argument("--min-track-points", type=int, default=3)
    parser.add_argument("--min-duration-days", type=float, default=2.0)
    parser.add_argument("--min-lon-span", type=float, default=12.0)
    parser.add_argument("--dedup-time-overlap-frac", type=float, default=0.55)
    parser.add_argument("--dedup-lon-overlap-frac", type=float, default=0.55)
    parser.add_argument("--plot-start", default=None)
    parser.add_argument("--plot-end", default=None)
    parser.add_argument("--background-max-mm-h", type=float, default=10.0)
    parser.add_argument("--no-endpoint-qc", action="store_true")
    return parser.parse_args()


def first_data_var(ds: xr.Dataset) -> str:
    return next(iter(ds.data_vars))


def speed_ms_to_deg_day(speed_ms: float) -> float:
    return speed_ms * SECONDS_PER_DAY / M_PER_DEG_LON_EQUATOR


def infer_time_step_days(time: xr.DataArray) -> float:
    values = pd.to_datetime(time.values)
    if len(values) < 2:
        return 1.0
    deltas = np.diff(values.values).astype("timedelta64[s]").astype(float) / SECONDS_PER_DAY
    return float(np.nanmedian(deltas))


def select_lat_lon(da: xr.DataArray, lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> xr.DataArray:
    if da.lat.values[0] <= da.lat.values[-1]:
        da = da.sel(lat=slice(lat_min, lat_max))
    else:
        da = da.sel(lat=slice(lat_max, lat_min))
    return da.sel(lon=slice(lon_min, lon_max))


def load_dataarray(path: Path, varname: str | None) -> xr.DataArray:
    ds = xr.open_dataset(path)
    name = varname if varname is not None else first_data_var(ds)
    if name not in ds:
        raise KeyError(f"{name!r} not found in {path}. Available: {list(ds.data_vars)}")
    return ds[name]


def load_hovmollers(args: argparse.Namespace) -> tuple[xr.DataArray, xr.DataArray]:
    filtered = load_dataarray(args.filtered_pr, args.filtered_var)
    raw = load_dataarray(args.raw_pr, args.raw_var)

    time_slice = slice(f"{args.year}-01-01", f"{args.year}-12-31")
    filtered = select_lat_lon(filtered.sel(time=time_slice), args.lat_min, args.lat_max, args.lon_min, args.lon_max)
    raw = select_lat_lon(raw.sel(time=time_slice), args.lat_min, args.lat_max, args.lon_min, args.lon_max)
    raw = raw.interp(time=filtered.time, lon=filtered.lon, method="nearest")

    raw_units = str(raw.attrs.get("units", "")).lower()
    raw_sample_max = float(raw.isel(time=slice(0, min(30, raw.sizes["time"]))).max(skipna=True))
    convert_raw = args.raw_scale == "kg-m2-s-to-mm-day" or (
        args.raw_scale == "auto" and ("kg" in raw_units or raw_sample_max < 0.1)
    )
    if convert_raw:
        raw = raw * SECONDS_PER_DAY
        raw.attrs["units"] = "mm/day"
        raw.attrs["conversion_note"] = "multiplied by 86400 from kg m-2 s-1-like precipitation flux"

    weights = np.cos(np.deg2rad(filtered.lat))
    filtered_hov = filtered.weighted(weights).mean("lat").load()
    raw_weights = np.cos(np.deg2rad(raw.lat))
    raw_hov = raw.weighted(raw_weights).mean("lat").load()
    filtered_hov.name = "kelvin_filtered_pr_mm_day"
    raw_hov.name = "raw_pr_mm_day"
    return filtered_hov, raw_hov


def identify_candidates(hov: xr.DataArray, threshold: float, min_peak_distance_days: float) -> pd.DataFrame:
    rows = []
    times = pd.to_datetime(hov.time.values)
    time_step = infer_time_step_days(hov.time)
    min_distance_steps = max(1, int(round(min_peak_distance_days / time_step)))

    for lon_idx, lon in enumerate(hov.lon.values):
        series = np.asarray(hov.isel(lon=lon_idx).values, dtype=float)
        peak_idx, props = find_peaks(series, height=threshold, distance=min_distance_steps)
        for time_idx, height in zip(peak_idx, props["peak_heights"]):
            rows.append(
                {
                    "candidate_id": len(rows),
                    "time_idx": int(time_idx),
                    "time": times[time_idx],
                    "lon_idx": int(lon_idx),
                    "lon": float(lon),
                    "filtered_pr_mm_day": float(height),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["candidate_id", "time_idx", "time", "lon_idx", "lon", "filtered_pr_mm_day"],
    )


def connect_tracks(candidates: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if candidates.empty:
        return candidates.assign(track_id=pd.Series(dtype=int))

    min_speed = speed_ms_to_deg_day(args.min_speed_ms)
    max_speed = speed_ms_to_deg_day(args.max_speed_ms)
    target_speed = speed_ms_to_deg_day(args.target_speed_ms)

    tracks: list[dict] = []
    assigned = []
    next_track_id = 1
    ordered = candidates.sort_values(["time_idx", "filtered_pr_mm_day"], ascending=[True, False])

    for row in ordered.itertuples(index=False):
        best_track = None
        best_score = np.inf
        for track in tracks:
            last = track["last"]
            dt = row.time_idx - last["time_idx"]
            if dt <= 0 or dt > args.max_gap_days:
                continue
            dlon = row.lon - last["lon"]
            if dlon <= 0:
                continue
            speed = dlon / dt
            if speed < min_speed or speed > max_speed:
                continue
            score = abs(speed - target_speed) + 0.18 * dt - 0.08 * row.filtered_pr_mm_day
            if score < best_score:
                best_score = score
                best_track = track

        point = row._asdict()
        if best_track is None:
            track_id = next_track_id
            next_track_id += 1
            tracks.append({"track_id": track_id, "last": point})
        else:
            track_id = best_track["track_id"]
            best_track["last"] = point
        point["track_id"] = track_id
        assigned.append(point)

    return pd.DataFrame(assigned)


def add_raw_values(points: pd.DataFrame, raw_hov: xr.DataArray) -> pd.DataFrame:
    if points.empty:
        out = points.copy()
        out["raw_pr_mm_day"] = pd.Series(dtype=float)
        return out
    time_da = xr.DataArray(pd.to_datetime(points.time).values.astype("datetime64[ns]"), dims="point")
    lon_da = xr.DataArray(points.lon.values, dims="point")
    out = points.copy()
    out["raw_pr_mm_day"] = raw_hov.interp(time=time_da, lon=lon_da, method="nearest").values
    return out


def trim_track_endpoints(points: pd.DataFrame, threshold: float, apply_qc: bool) -> pd.DataFrame:
    if points.empty:
        return points
    if not apply_qc:
        return points.copy()

    kept = []
    for _, group in points.sort_values(["track_id", "time_idx"]).groupby("track_id"):
        valid_pos = np.flatnonzero(group.raw_pr_mm_day.values >= threshold)
        if valid_pos.size == 0:
            continue
        kept.append(group.iloc[valid_pos[0] : valid_pos[-1] + 1])
    if not kept:
        return points.iloc[0:0].copy()
    return pd.concat(kept, ignore_index=True)


def summarize_tracks(points: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if points.empty:
        columns = [
            "track_id",
            "n_points",
            "enhancement_time",
            "suppression_time",
            "enhancement_lon",
            "suppression_lon",
            "duration_days",
            "lon_span",
            "speed_deg_day",
            "speed_ms",
            "mean_filtered_pr_mm_day",
            "peak_filtered_pr_mm_day",
            "mean_raw_pr_mm_day",
            "peak_raw_pr_mm_day",
        ]
        return pd.DataFrame(columns=columns)

    rows = []
    for track_id, group in points.sort_values("time_idx").groupby("track_id"):
        if len(group) < args.min_track_points:
            continue
        first = group.iloc[0]
        last = group.iloc[-1]
        duration_days = max(0.0, float(last.time_idx - first.time_idx) * infer_time_step_days_from_points(group))
        lon_span = float(last.lon - first.lon)
        if duration_days < args.min_duration_days or lon_span < args.min_lon_span:
            continue
        speed_deg_day = lon_span / duration_days if duration_days > 0 else np.nan
        rows.append(
            {
                "track_id": int(track_id),
                "n_points": int(len(group)),
                "enhancement_time": pd.Timestamp(first.time),
                "suppression_time": pd.Timestamp(last.time),
                "enhancement_lon": float(first.lon),
                "suppression_lon": float(last.lon),
                "duration_days": duration_days,
                "lon_span": lon_span,
                "speed_deg_day": speed_deg_day,
                "speed_ms": speed_deg_day * M_PER_DEG_LON_EQUATOR / SECONDS_PER_DAY,
                "mean_filtered_pr_mm_day": float(group.filtered_pr_mm_day.mean()),
                "peak_filtered_pr_mm_day": float(group.filtered_pr_mm_day.max()),
                "mean_raw_pr_mm_day": float(group.raw_pr_mm_day.mean()),
                "peak_raw_pr_mm_day": float(group.raw_pr_mm_day.max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["enhancement_time", "enhancement_lon"]).reset_index(drop=True)


def interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def remove_duplicate_tracks(summary: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if summary.empty:
        return summary

    stats = summary.copy()
    stats["start_ord"] = pd.to_datetime(stats["enhancement_time"]).map(pd.Timestamp.toordinal)
    stats["end_ord"] = pd.to_datetime(stats["suppression_time"]).map(pd.Timestamp.toordinal)
    stats = stats.sort_values(
        ["peak_filtered_pr_mm_day", "mean_filtered_pr_mm_day", "lon_span"],
        ascending=False,
    )

    kept_rows = []
    for row in stats.itertuples(index=False):
        duplicate = False
        for kept in kept_rows:
            time_overlap = interval_overlap(row.start_ord, row.end_ord, kept.start_ord, kept.end_ord)
            lon_overlap = interval_overlap(
                row.enhancement_lon,
                row.suppression_lon,
                kept.enhancement_lon,
                kept.suppression_lon,
            )
            time_frac = time_overlap / max(1.0, min(row.duration_days, kept.duration_days))
            lon_frac = lon_overlap / max(1.0, min(row.lon_span, kept.lon_span))
            if time_frac >= args.dedup_time_overlap_frac and lon_frac >= args.dedup_lon_overlap_frac:
                duplicate = True
                break
        if not duplicate:
            kept_rows.append(row)

    out = pd.DataFrame([row._asdict() for row in kept_rows])
    out = out.drop(columns=["start_ord", "end_ord"])
    return out.sort_values(["enhancement_time", "enhancement_lon"]).reset_index(drop=True)


def infer_time_step_days_from_points(points: pd.DataFrame) -> float:
    times = pd.to_datetime(points.time.sort_values().unique())
    if len(times) < 2:
        return 1.0
    deltas = np.diff(times).astype("timedelta64[s]").astype(float) / SECONDS_PER_DAY
    return float(np.nanmedian(deltas))


def filter_points_to_summary(points: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return points.iloc[0:0].copy()
    out = points[points.track_id.isin(summary.track_id)].copy()
    new_ids = {old: new for new, old in enumerate(summary.track_id, start=1)}
    out["track_id_original"] = out["track_id"].astype(int)
    out["track_id"] = out["track_id"].map(new_ids).astype(int)
    summary["track_id_original"] = summary["track_id"].astype(int)
    summary["track_id"] = summary["track_id"].map(new_ids).astype(int)
    return out.sort_values(["track_id", "time_idx"]).reset_index(drop=True)


def write_method_file(args: argparse.Namespace, filtered_hov: xr.DataArray, summary: pd.DataFrame) -> None:
    sigma = float(filtered_hov.std(skipna=True))
    min_speed = speed_ms_to_deg_day(args.min_speed_ms)
    max_speed = speed_ms_to_deg_day(args.max_speed_ms)
    text = f"""CCKW precipitation trajectory tracking

Input filtered pr: {args.filtered_pr}
Input raw pr: {args.raw_pr}
Raw pr scaling: {args.raw_scale}
Analysis window: {args.year}-01-01 to {args.year}-12-31
Latitude mean: {args.lat_min:g} to {args.lat_max:g}
Longitude range: {args.lon_min:g} to {args.lon_max:g}

Threshold: {args.threshold_mm_day:g} mm day-1 ({args.threshold_mm_day / 24:g} mm h-1)
Filtered hovmoller std in selected window: {sigma:g} mm day-1
Speed gate: {args.min_speed_ms:g}-{args.max_speed_ms:g} m s-1 ({min_speed:g}-{max_speed:g} deg day-1)
Endpoint QC with raw pr: {not args.no_endpoint_qc}
Minimum retained track length: {args.min_track_points} points, {args.min_duration_days:g} days, {args.min_lon_span:g} degrees

Retained tracks: {len(summary)}
"""
    (args.out_dir / "cckw_pr_tracking_method.txt").write_text(text)


def plot_tracks(filtered_hov: xr.DataArray, raw_hov: xr.DataArray, points: pd.DataFrame, args: argparse.Namespace) -> None:
    plot_start = args.plot_start or f"{args.year}-01-01"
    plot_end = args.plot_end or f"{args.year}-03-31"
    raw_plot = raw_hov.sel(time=slice(plot_start, plot_end)) / MM_H_TO_MM_DAY
    filtered_plot = filtered_hov.sel(time=slice(plot_start, plot_end))
    if points.empty:
        plot_points = points.copy()
    else:
        plot_points = points[
            (pd.to_datetime(points.time) >= pd.Timestamp(plot_start))
            & (pd.to_datetime(points.time) <= pd.Timestamp(plot_end))
        ]

    fig, ax = plt.subplots(figsize=(7.0, 8.8), constrained_layout=True)
    levels = [0.0, 0.01, 0.05, 0.10, 0.25, 1.0, 2.0, 5.0, args.background_max_mm_h]
    colors = ["white", "0.62", "#8bd2dd", "#28e84e", "#8ac926", "#ffe100", "#ff9f1c", "#ff7f0e"]
    cf = ax.contourf(
        raw_plot.lon.values,
        pd.to_datetime(raw_plot.time.values),
        raw_plot.values,
        levels=levels,
        colors=colors,
        extend="max",
    )
    ax.contour(
        filtered_plot.lon.values,
        pd.to_datetime(filtered_plot.time.values),
        filtered_plot.values,
        levels=[args.threshold_mm_day],
        colors="0.25",
        linewidths=0.45,
        alpha=0.55,
    )

    for _, group in plot_points.groupby("track_id"):
        group = group.sort_values("time_idx")
        x = group.lon.values
        y = pd.to_datetime(group.time.values)
        ax.plot(x, y, color="black", linewidth=3.4, solid_capstyle="round", zorder=5)
        ax.plot(x, y, color="red", linewidth=1.35, solid_capstyle="round", zorder=6)
        ax.scatter(x[0], y[0], s=48, color="blue", edgecolor="navy", linewidth=0.7, zorder=7)
        ax.scatter(x[-1], y[-1], s=64, color="magenta", marker="x", linewidth=2.0, zorder=7)

    ax.invert_yaxis()
    ax.set_xlabel("Longitudes (deg E)")
    ax.set_ylabel("")
    ax.set_title(
        f"Tracked CCKW precipitation trajectories, {args.lat_min:g} to {args.lat_max:g}, {args.year}"
    )
    ax.yaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.08, shrink=0.82)
    cbar.set_label("raw pr (mm h$^{-1}$)")
    fig.savefig(args.out_dir / f"cckw_pr_tracks_hovmoller_{args.year}.png", dpi=220, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7.0, 8.8), constrained_layout=True)
    filtered_limit = max(2.0, args.threshold_mm_day * 2.5)
    pc = ax.pcolormesh(
        filtered_plot.lon.values,
        pd.to_datetime(filtered_plot.time.values),
        filtered_plot.values,
        shading="auto",
        cmap="RdBu_r",
        vmin=-filtered_limit,
        vmax=filtered_limit,
    )
    for _, group in plot_points.groupby("track_id"):
        group = group.sort_values("time_idx")
        ax.plot(group.lon, pd.to_datetime(group.time), color="black", linewidth=3.2, zorder=5)
        ax.plot(group.lon, pd.to_datetime(group.time), color="yellow", linewidth=1.2, zorder=6)
        ax.scatter(group.lon.iloc[0], pd.Timestamp(group.time.iloc[0]), s=46, color="blue", zorder=7)
        ax.scatter(group.lon.iloc[-1], pd.Timestamp(group.time.iloc[-1]), s=64, color="magenta", marker="x", zorder=7)
    ax.invert_yaxis()
    ax.set_xlabel("Longitudes (deg E)")
    ax.set_title("Filtered precipitation field with retained tracks")
    ax.yaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.08, shrink=0.82, label="Kelvin-filtered pr (mm day$^{-1}$)")
    fig.savefig(args.out_dir / f"cckw_pr_tracks_filtered_hovmoller_{args.year}.png", dpi=220, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    filtered_hov, raw_hov = load_hovmollers(args)
    candidates = identify_candidates(filtered_hov, args.threshold_mm_day, args.min_peak_distance_days)
    connected = connect_tracks(candidates, args)
    connected = add_raw_values(connected, raw_hov)
    trimmed = trim_track_endpoints(connected, args.threshold_mm_day, not args.no_endpoint_qc)
    summary = summarize_tracks(trimmed, args)
    summary = remove_duplicate_tracks(summary, args)
    points = filter_points_to_summary(trimmed, summary)

    filtered_hov.to_netcdf(args.out_dir / f"kelvin_filtered_pr_hovmoller_{args.year}.nc")
    raw_hov.to_netcdf(args.out_dir / f"raw_pr_hovmoller_{args.year}.nc")
    candidates.to_csv(args.out_dir / f"cckw_pr_candidates_{args.year}.csv", index=False)
    connected.to_csv(args.out_dir / f"cckw_pr_connected_points_before_qc_{args.year}.csv", index=False)
    points.to_csv(args.out_dir / f"tracked_cckw_pr_points_{args.year}.csv", index=False)
    summary.to_csv(args.out_dir / f"tracked_cckw_pr_summary_{args.year}.csv", index=False)
    write_method_file(args, filtered_hov, summary)
    plot_tracks(filtered_hov, raw_hov, points, args)

    print(f"Candidates: {len(candidates)}")
    print(f"Retained tracks: {len(summary)}")
    if not summary.empty:
        cols = ["duration_days", "lon_span", "speed_ms", "peak_filtered_pr_mm_day", "peak_raw_pr_mm_day"]
        print(summary[cols].describe().round(2).to_string())
        print(summary.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
