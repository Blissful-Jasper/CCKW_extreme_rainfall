"""Verify MCS characteristics composited by Kelvin/CCKW phase.

The phase definition follows notebooks/Wave_phase/wave_phase_pr_plot.ipynb:
standardized Kelvin signal and standardized tendency define an 8-phase phase
space, with weak-amplitude samples masked out.
"""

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
KELVIN_PATH = PROJECT / "outputs/kelvin_p99_spatial_temporal/cache/kelvin_olr_cntl_lat-30_30_nharm3.nc"
MCS_ROOT = PROJECT / "notebooks/CCKW_MCS_extreme_phase_1980/cache/cntl_mcs_object_time_mcsflag_1980"
TRACK_SUMMARY_PATH = PROJECT / "data/MCSs_tracking_Moaap/combined/cntl/cntl_monthly_tracks_combined.csv"
OUT_DIR = PROJECT / "outputs/mcs_kelvin_phase_composite_1980"

YEAR = 1980
REGION_LAT = (5.0, 10.0)
REGION_LON = (150.0, 300.0)
ACTIVE_PHASE = 5
PHASES = np.arange(1, 9)
MIN_AMPLITUDE = 1.0
MIN_MCS_POINTS = 3


def first_data_var(ds: xr.Dataset) -> str:
    return next(iter(ds.data_vars))


def build_phase_space(signal: xr.DataArray, active_phase: int = ACTIVE_PHASE) -> xr.Dataset:
    tendency = signal.differentiate("time")
    a = tendency / tendency.std("time", skipna=True)
    b = signal / signal.std("time", skipna=True)
    amp = np.sqrt(a**2 + b**2)
    theta = (xr.apply_ufunc(np.arctan2, a, b) + 2 * np.pi) % (2 * np.pi)
    sector = np.floor(theta / (np.pi / 4)).astype(int)
    phase = ((sector + active_phase - 1) % 8) + 1
    return xr.Dataset(
        {
            "signal_std": b,
            "tendency_std": a,
            "amplitude": amp,
            "phase": phase.where(amp > MIN_AMPLITUDE),
        }
    )


def load_kelvin_phase() -> xr.Dataset:
    ds = xr.open_dataset(KELVIN_PATH)
    name = "kelvin_olr" if "kelvin_olr" in ds else first_data_var(ds)
    convective_kelvin = -ds[name]
    region = convective_kelvin.sel(lat=slice(*REGION_LAT), lon=slice(*REGION_LON))
    weights = np.cos(np.deg2rad(region["lat"]))
    hov = region.weighted(weights).mean("lat").sel(time=slice(f"{YEAR}-01-01", f"{YEAR}-12-31")).load()
    phase_ds = build_phase_space(hov)
    phase_ds["kelvin_signal"] = hov
    return phase_ds


def read_mcs_points() -> pd.DataFrame:
    frames = []
    for day in pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D"):
        path = MCS_ROOT / f"mcs_mask_{day:%Y%m%d}.csv"
        if not path.exists():
            continue
        daily = pd.read_csv(path, parse_dates=["time"])
        daily["centroid_lon"] = np.mod(daily["centroid_lon"], 360.0)
        daily = daily[
            daily["centroid_lat"].between(*REGION_LAT)
            & daily["centroid_lon"].between(*REGION_LON)
        ]
        if not daily.empty:
            frames.append(daily)
    if not frames:
        return pd.DataFrame()

    points = pd.concat(frames, ignore_index=True)
    counts = points.groupby("global_track_id").size()
    points = points[points["global_track_id"].isin(counts[counts >= MIN_MCS_POINTS].index)].copy()

    tracks = pd.read_csv(TRACK_SUMMARY_PATH)
    tracks = tracks.query("source_year == @YEAR and mcs_flag == 1").copy()
    return points.merge(
        tracks[["global_track_id", "duration_h", "max_area_km2", "max_pr_mm_h", "min_tb_K"]],
        on="global_track_id",
        how="left",
    )


def sample_phase_at_mcs(points: pd.DataFrame, phase_ds: xr.Dataset) -> pd.DataFrame:
    point_ds = xr.Dataset(
        coords={
            "point": np.arange(len(points)),
            "time": ("point", points["time"].values.astype("datetime64[ns]")),
            "lon": ("point", np.mod(points["centroid_lon"].values, 360.0)),
        }
    )
    sampled = phase_ds[["phase", "amplitude", "signal_std", "tendency_std"]].interp(
        time=point_ds["time"],
        lon=point_ds["lon"],
        method="nearest",
    )
    out = points.copy()
    out["kelvin_phase"] = sampled["phase"].values
    out["kelvin_amplitude"] = sampled["amplitude"].values
    out["kelvin_signal_std"] = sampled["signal_std"].values
    out["kelvin_tendency_std"] = sampled["tendency_std"].values
    return out.dropna(subset=["kelvin_phase", "duration_h", "max_area_km2", "max_pr_mm_h"])


def assign_event_phase(samples: pd.DataFrame) -> pd.DataFrame:
    hits = (
        samples.groupby(["global_track_id", "kelvin_phase"])
        .agg(
            n_points_in_phase=("time", "size"),
            mean_kelvin_amplitude=("kelvin_amplitude", "mean"),
            local_max_mask_area_km2=("mask_area_km2", "max"),
            duration_h=("duration_h", "first"),
            max_area_km2=("max_area_km2", "first"),
            max_pr_mm_h=("max_pr_mm_h", "first"),
            min_tb_K=("min_tb_K", "first"),
        )
        .reset_index()
    )
    return (
        hits.sort_values(["global_track_id", "n_points_in_phase", "mean_kelvin_amplitude"], ascending=[True, False, False])
        .drop_duplicates("global_track_id", keep="first")
        .assign(kelvin_phase=lambda df: df["kelvin_phase"].astype(int))
    )


def summarize_by_phase(event_phase: pd.DataFrame, phase_ds: xr.Dataset) -> pd.DataFrame:
    exposure = phase_ds["phase"].to_series().dropna().astype(int).value_counts().rename("phase_gridpoint_days")
    summary = (
        event_phase.groupby("kelvin_phase")
        .agg(
            n_mcs=("global_track_id", "nunique"),
            mean_duration_h=("duration_h", "mean"),
            mean_max_area_km2=("max_area_km2", "mean"),
            mean_max_pr_mm_h=("max_pr_mm_h", "mean"),
            mean_local_max_mask_area_km2=("local_max_mask_area_km2", "mean"),
        )
        .reindex(PHASES)
        .rename_axis("kelvin_phase")
        .reset_index()
    )
    summary = summary.merge(exposure.rename_axis("kelvin_phase").reset_index(), on="kelvin_phase", how="left")
    summary["mcs_per_100_phase_gridpoint_days"] = 100 * summary["n_mcs"] / summary["phase_gridpoint_days"]
    return summary


def plot_phase_summary(summary: pd.DataFrame, phase_ds: xr.Dataset) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    metrics = [
        ("mcs_per_100_phase_gridpoint_days", "MCS events per 100 phase gridpoint-days"),
        ("mean_duration_h", "Mean duration (h)"),
        ("mean_max_area_km2", "Mean max area (km$^2$)"),
        ("mean_max_pr_mm_h", "Mean max precipitation (mm h$^{-1}$)"),
        ("mean_local_max_mask_area_km2", "Mean local mask area (km$^2$)"),
    ]

    for ax, (metric, label) in zip(axes.ravel()[:5], metrics):
        ax.plot(summary["kelvin_phase"], summary[metric], marker="o", color="tab:red", linewidth=2)
        ax.set_xticks(PHASES)
        ax.set_xlabel("Kelvin phase")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, linewidth=0.4, alpha=0.5)

    ax = axes.ravel()[5]
    scatter = ax.scatter(
        phase_ds["signal_std"].values.ravel(),
        phase_ds["tendency_std"].values.ravel(),
        c=phase_ds["phase"].values.ravel(),
        s=4,
        cmap="twilight_shifted",
        vmin=1,
        vmax=8,
        alpha=0.45,
    )
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.axvline(0, color="0.2", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Kelvin signal (std)")
    ax.set_ylabel("Kelvin tendency (std)")
    ax.set_title("Kelvin phase space")
    fig.colorbar(scatter, ax=ax, ticks=PHASES, label="phase")
    fig.suptitle("1980 MCS characteristics composited by Kelvin phase, 5-10N, 150-300E", y=1.02)
    fig.savefig(OUT_DIR / "mcs_characteristics_by_kelvin_phase_1980.png", dpi=220, bbox_inches="tight")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    phase_ds = load_kelvin_phase()
    mcs_points = read_mcs_points()
    samples = sample_phase_at_mcs(mcs_points, phase_ds)
    event_phase = assign_event_phase(samples)
    summary = summarize_by_phase(event_phase, phase_ds)

    phase_ds.to_netcdf(OUT_DIR / "kelvin_phase_5-10N_150-300E_1980.nc")
    samples.to_csv(OUT_DIR / "mcs_centroid_samples_by_kelvin_phase_1980.csv", index=False)
    event_phase.to_csv(OUT_DIR / "mcs_event_dominant_kelvin_phase_1980.csv", index=False)
    summary.to_csv(OUT_DIR / "mcs_characteristics_by_kelvin_phase_1980.csv", index=False)
    plot_phase_summary(summary, phase_ds)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
