"""Track local CCKW active/suppressed crests in a regional Hovmoller field."""

from __future__ import annotations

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
KELVIN_PATH = PROJECT / "outputs/kelvin_p99_spatial_temporal/cache/kelvin_olr_cntl_lat-30_30_nharm3.nc"
OUT_DIR = PROJECT / "outputs/cckw_crest_tracks_1980"

YEAR = 1980
REGION_LAT = (5.0, 10.0)
REGION_LON = (150.0, 300.0)
CLIM_YEARS = (1981, 2019)
CLIM_MONTHS = (7, 8, 9)
THRESHOLD_STD = 1.0
MIN_PEAK_DISTANCE_DAYS = 3

MAX_GAP_DAYS = 2
MIN_SPEED_DEG_DAY = 4.0
MAX_SPEED_DEG_DAY = 25.0
TARGET_SPEED_DEG_DAY = 12.0
MIN_TRACK_POINTS = 4
MIN_TRACK_LON_SPAN = 20.0
DEDUP_MIN_TIME_OVERLAP_FRAC = 0.55
DEDUP_MIN_LON_OVERLAP_FRAC = 0.55

COLORS = {"active": "tab:red", "suppressed": "tab:blue"}


def first_data_var(ds: xr.Dataset) -> str:
    return next(iter(ds.data_vars))


def load_regional_hovmoller() -> xr.DataArray:
    ds = xr.open_dataset(KELVIN_PATH)
    name = "kelvin_olr" if "kelvin_olr" in ds else first_data_var(ds)
    convective_kelvin = -ds[name]
    region = convective_kelvin.sel(lat=slice(*REGION_LAT), lon=slice(*REGION_LON))
    weights = np.cos(np.deg2rad(region["lat"]))
    hov = region.weighted(weights).mean("lat").load()

    clim = hov.sel(time=slice(f"{CLIM_YEARS[0]}-01-01", f"{CLIM_YEARS[1]}-12-31"))
    clim = clim.sel(time=clim["time"].dt.month.isin(CLIM_MONTHS))
    std_by_lon = clim.std("time", skipna=True)
    return (hov / std_by_lon).sel(time=slice(f"{YEAR}-01-01", f"{YEAR}-12-31"))


def identify_crest_candidates(hov_std: xr.DataArray) -> pd.DataFrame:
    rows = []
    times = pd.to_datetime(hov_std["time"].values)
    for lon_idx, lon in enumerate(hov_std["lon"].values):
        series = hov_std.isel(lon=lon_idx).values
        active_idx, _ = find_peaks(series, height=THRESHOLD_STD, distance=MIN_PEAK_DISTANCE_DAYS)
        suppressed_idx, _ = find_peaks(-series, height=THRESHOLD_STD, distance=MIN_PEAK_DISTANCE_DAYS)
        for state, indices in [("active", active_idx), ("suppressed", suppressed_idx)]:
            for time_idx in indices:
                rows.append(
                    {
                        "candidate_id": len(rows),
                        "time_idx": int(time_idx),
                        "time": times[time_idx],
                        "lon_idx": int(lon_idx),
                        "lon": float(lon),
                        "state": state,
                        "kelvin_std": float(series[time_idx]),
                        "abs_strength": float(abs(series[time_idx])),
                    }
                )
    return pd.DataFrame(rows)


def connect_tracks(candidates: pd.DataFrame) -> pd.DataFrame:
    assigned_rows = []
    next_track_id = 1

    for state, state_candidates in candidates.groupby("state"):
        tracks: list[dict] = []
        ordered = state_candidates.sort_values(["time_idx", "abs_strength"], ascending=[True, False])
        for row in ordered.itertuples(index=False):
            best_track = None
            best_score = np.inf
            for track in tracks:
                last = track["last"]
                dt = row.time_idx - last["time_idx"]
                if dt <= 0 or dt > MAX_GAP_DAYS:
                    continue
                dlon = row.lon - last["lon"]
                speed = dlon / dt
                if speed < MIN_SPEED_DEG_DAY or speed > MAX_SPEED_DEG_DAY:
                    continue
                score = abs(speed - TARGET_SPEED_DEG_DAY) - 0.25 * row.abs_strength + 0.2 * dt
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
            assigned_rows.append(point)

    tracked = pd.DataFrame(assigned_rows)
    track_stats = (
        tracked.groupby("track_id")
        .agg(
            state=("state", "first"),
            n_points=("candidate_id", "size"),
            start_time=("time", "min"),
            end_time=("time", "max"),
            lon_start=("lon", "min"),
            lon_end=("lon", "max"),
            mean_abs_strength=("abs_strength", "mean"),
            peak_abs_strength=("abs_strength", "max"),
        )
        .reset_index()
    )
    track_stats["duration_days"] = (track_stats["end_time"] - track_stats["start_time"]).dt.days + 1
    track_stats["lon_span"] = track_stats["lon_end"] - track_stats["lon_start"]
    keep = track_stats.query("n_points >= @MIN_TRACK_POINTS and lon_span >= @MIN_TRACK_LON_SPAN")
    return tracked.merge(keep[["track_id"]], on="track_id", how="inner"), keep


def interval_overlap(a0, a1, b0, b1) -> float:
    left = max(a0, b0)
    right = min(a1, b1)
    return max(0.0, float(right - left))


def remove_duplicate_tracks(tracked: pd.DataFrame, track_stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = track_stats.copy()
    stats["start_idx"] = pd.to_datetime(stats["start_time"]).map(pd.Timestamp.toordinal)
    stats["end_idx"] = pd.to_datetime(stats["end_time"]).map(pd.Timestamp.toordinal)
    stats = stats.sort_values(["peak_abs_strength", "mean_abs_strength", "lon_span"], ascending=False)

    kept_rows = []
    for row in stats.itertuples(index=False):
        duplicate = False
        for kept in kept_rows:
            if row.state != kept.state:
                continue
            time_overlap = interval_overlap(row.start_idx, row.end_idx, kept.start_idx, kept.end_idx)
            lon_overlap = interval_overlap(row.lon_start, row.lon_end, kept.lon_start, kept.lon_end)
            time_frac = time_overlap / max(1.0, min(row.duration_days, kept.duration_days))
            lon_frac = lon_overlap / max(1.0, min(row.lon_span, kept.lon_span))
            if time_frac >= DEDUP_MIN_TIME_OVERLAP_FRAC and lon_frac >= DEDUP_MIN_LON_OVERLAP_FRAC:
                duplicate = True
                break
        if not duplicate:
            kept_rows.append(row)

    kept = pd.DataFrame([r._asdict() for r in kept_rows])
    kept = kept.drop(columns=["start_idx", "end_idx"]).sort_values(["state", "start_time", "lon_start"])
    return tracked.merge(kept[["track_id"]], on="track_id", how="inner"), kept


def plot_tracks(hov_std: xr.DataArray, tracked: pd.DataFrame, track_stats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 5.8), constrained_layout=True)
    pc = ax.pcolormesh(
        pd.to_datetime(hov_std["time"].values),
        hov_std["lon"].values,
        hov_std.T,
        shading="auto",
        cmap="RdBu_r",
        vmin=-2.5,
        vmax=2.5,
    )
    for track_id, group in tracked.groupby("track_id"):
        state = group["state"].iloc[0]
        group = group.sort_values("time")
        ax.plot(group["time"], group["lon"], color=COLORS[state], linewidth=1.5, alpha=0.8)
        ax.scatter(group["time"], group["lon"], color=COLORS[state], s=18, edgecolor="white", linewidth=0.25)

    ax.set_xlabel("Date")
    ax.set_ylabel("Longitude")
    ax.set_title("Tracked local CCKW crests/troughs, 5-10N, 150-300E, 1980")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.colorbar(pc, ax=ax, label="Kelvin signal / JAS std at each longitude")
    fig.savefig(OUT_DIR / "tracked_cckw_crests_on_hovmoller_1980.png", dpi=220, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for state, stats in track_stats.groupby("state"):
        ax.scatter(stats["lon_start"], stats["duration_days"], s=28, color=COLORS[state], alpha=0.75, label=state)
    ax.set_xlabel("Track start longitude")
    ax.set_ylabel("Track duration (days)")
    ax.set_title("CCKW crest-track duration")
    ax.legend(frameon=False)
    fig.savefig(OUT_DIR / "cckw_crest_track_duration_1980.png", dpi=220, bbox_inches="tight")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hov_std = load_regional_hovmoller()
    candidates = identify_crest_candidates(hov_std)
    tracked, track_stats = connect_tracks(candidates)
    tracked, track_stats = remove_duplicate_tracks(tracked, track_stats)

    hov_std.to_netcdf(OUT_DIR / "kelvin_hovmoller_std_5-10N_150-300E_1980.nc")
    candidates.to_csv(OUT_DIR / "cckw_crest_candidates_1980.csv", index=False)
    tracked.to_csv(OUT_DIR / "tracked_cckw_crest_points_1980.csv", index=False)
    track_stats.to_csv(OUT_DIR / "tracked_cckw_crest_summary_1980.csv", index=False)
    plot_tracks(hov_std, tracked, track_stats)

    print(track_stats.groupby("state").size().rename("n_tracks").to_string())
    print(track_stats.groupby("state")[["duration_days", "lon_span", "mean_abs_strength"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
