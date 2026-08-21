#!/usr/bin/env python3
"""Diagnose CNTL/P4K P99 precipitation extremes and their Kelvin-wave phase.

Two event definitions are intentionally reported:

``relative_P99``
    Each experiment uses its own local P99 threshold.  This describes its own
    climatological tail.  Its all-day frequency is expected to be about 1 % by
    construction, so it is *not* the primary warming-frequency diagnostic.
``fixed_CNTL_P99``
    The CNTL local P99 threshold is applied to CNTL and P4K.  This is the
    primary diagnostic of changes in the occurrence and intensity of a fixed
    present-climate extreme.

Kelvin convection is diagnosed independently in each experiment from filtered
OLR: ``-OLR_kelvin >= sigma * temporal_SD(OLR_kelvin)`` at the same grid point.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/m301257_matplotlib")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path("/work/mh1498/m301257")
CODE_DIR = BASE_DIR / "code_extreme_event"
DATA_DIR = BASE_DIR / "Kelvin_wave_response_warming_2026" / "processed_data_lat_30" / "2d_layers"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from wave_tools.filters import CCKWFilter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cntl-pr", type=Path, default=DATA_DIR / "pr_cntl" / "pr_2deg_interp.nc")
    parser.add_argument("--p4k-pr", type=Path, default=DATA_DIR / "pr_p4k" / "pr_2deg_interp.nc")
    parser.add_argument("--cntl-olr", type=Path, default=DATA_DIR / "rlut_cntl" / "rlut_2deg_interp.nc")
    parser.add_argument("--p4k-olr", type=Path, default=DATA_DIR / "rlut_p4k" / "rlut_2deg_interp.nc")
    parser.add_argument("--output-dir", type=Path, default=CODE_DIR / "outputs" / "kelvin_p99_spatial_temporal")
    parser.add_argument("--pr-var", default="pr")
    parser.add_argument("--olr-var", default="rlut")
    parser.add_argument("--pr-scale", type=float, default=86400.0, help="Conversion to mm day-1.")
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--response-lat-min", type=float, default=-30.0)
    parser.add_argument("--response-lat-max", type=float, default=30.0)
    parser.add_argument("--kelvin-active-lat-min", type=float, default=-20.0)
    parser.add_argument("--kelvin-active-lat-max", type=float, default=20.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--n-harm", type=int, default=3)
    parser.add_argument("--force-filter", action="store_true")
    return parser.parse_args()


def open_field(path: Path, variable: str, args: argparse.Namespace) -> xr.DataArray:
    """Load a daily field over the response latitude band."""
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        return (
            ds[variable].sortby("lat")
            .sel(lat=slice(args.response_lat_min, args.response_lat_max))
            # Float32 is ample for daily precipitation/OLR and halves the
            # working-memory requirement of the 5114-day tropical fields.
            .astype(np.float32)
            .load()
            .transpose("time", "lat", "lon")
        )


def without_quantile_coordinate(field: xr.DataArray) -> xr.DataArray:
    return field.drop_vars("quantile") if "quantile" in field.coords else field


def kelvin_cache_path(name: str, args: argparse.Namespace) -> Path:
    return args.output_dir / "cache" / f"kelvin_olr_{name}_lat{args.response_lat_min:g}_{args.response_lat_max:g}_nharm{args.n_harm}.nc"


def filtered_kelvin(olr: xr.DataArray | None, name: str, args: argparse.Namespace) -> xr.DataArray:
    """Read cached Wheeler--Kiladis Kelvin OLR or create the cache."""
    cache = kelvin_cache_path(name, args)
    if cache.exists() and not args.force_filter:
        with xr.open_dataset(cache) as ds:
            return ds["kelvin_olr"].astype(np.float32).load()
    if olr is None:
        raise ValueError("OLR is required when the Kelvin-filter cache does not exist.")

    kelvin = CCKWFilter(
        ds=olr,
        sel_dict={"lat": slice(args.response_lat_min, args.response_lat_max)},
        wave_name="kelvin",
        units=None,
        spd=1,
        n_workers=args.n_workers,
        verbose=True,
        n_harm=args.n_harm,
    ).process()
    kelvin = kelvin.astype(np.float32)
    kelvin.name = "kelvin_olr"
    kelvin.attrs["description"] = "Wheeler--Kiladis Kelvin-filtered OLR"
    cache.parent.mkdir(parents=True, exist_ok=True)
    kelvin.to_netcdf(cache)
    return kelvin


def phase_and_event_masks(
    precipitation: xr.DataArray, kelvin: xr.DataArray, threshold: xr.DataArray, args: argparse.Namespace
) -> xr.Dataset:
    """Return aligned extreme, Kelvin-active, and Kelvin-inactive masks."""
    precipitation, kelvin = xr.align(precipitation, kelvin, join="inner")
    threshold = threshold.sel(lat=precipitation.lat, lon=precipitation.lon)
    signal = -kelvin.sel(lat=slice(args.kelvin_active_lat_min, args.kelvin_active_lat_max))
    active = signal >= args.sigma * signal.std("time")
    precipitation, active = xr.align(precipitation, active, join="inner")
    valid = precipitation.notnull() & threshold.notnull()
    event = (precipitation > threshold) & valid
    return xr.Dataset(
        {
            "precipitation": precipitation,
            "valid": valid,
            "kelvin_active": active & valid,
            "event": event,
        }
    )


def safe_ratio(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    return xr.where(denominator > 0, numerator / denominator, np.nan)


def spatial_metrics(state: xr.Dataset) -> xr.Dataset:
    """Metrics at each grid point; frequency denominators are all valid days."""
    valid_days = state.valid.sum("time")
    event_days = state.event.sum("time")
    active_event = state.event & state.kelvin_active
    inactive_event = state.event & ~state.kelvin_active
    active_event_days = active_event.sum("time")
    inactive_event_days = inactive_event.sum("time")
    active_days = state.kelvin_active.sum("time")
    pr = state.precipitation
    return xr.Dataset(
        {
            "extreme_frequency_pct": 100 * safe_ratio(event_days, valid_days),
            "extreme_days": event_days,
            "active_extreme_days": active_event_days,
            "inactive_extreme_days": inactive_event_days,
            "active_extreme_frequency_pct": 100 * safe_ratio(active_event_days, valid_days),
            "active_share_of_extremes_pct": 100 * safe_ratio(active_event_days, event_days),
            "inactive_share_of_extremes_pct": 100 * safe_ratio(inactive_event_days, event_days),
            "kelvin_active_day_fraction_pct": 100 * safe_ratio(active_days, valid_days),
            "extreme_given_active_pct": 100 * safe_ratio(active_event_days, active_days),
            "all_extreme_intensity_mm_day": pr.where(state.event).mean("time", skipna=True),
            "active_extreme_intensity_mm_day": pr.where(active_event).mean("time", skipna=True),
            "inactive_extreme_intensity_mm_day": pr.where(inactive_event).mean("time", skipna=True),
        }
    )


def pooled_summary(state: xr.Dataset, method: str, experiment: str) -> dict[str, float | str]:
    """Return tropical pooled gridpoint-day counts, shares, and intensities."""
    count = lambda field: int(state[field].sum().item())
    valid = count("valid")
    event = count("event")
    active_event = int((state.event & state.kelvin_active).sum().item())
    inactive_event = int((state.event & ~state.kelvin_active).sum().item())
    pr = state.precipitation
    return {
        "threshold_method": method,
        "experiment": experiment,
        "valid_gridpoint_days": valid,
        "extreme_gridpoint_days": event,
        "active_kelvin_extreme_gridpoint_days": active_event,
        "inactive_kelvin_extreme_gridpoint_days": inactive_event,
        "extreme_frequency_pct": 100 * event / valid,
        "active_share_of_extremes_pct": 100 * active_event / event,
        "inactive_share_of_extremes_pct": 100 * inactive_event / event,
        "all_extreme_intensity_mm_day": float(pr.where(state.event).mean(skipna=True)),
        "active_extreme_intensity_mm_day": float(pr.where(state.event & state.kelvin_active).mean(skipna=True)),
        "inactive_extreme_intensity_mm_day": float(pr.where(state.event & ~state.kelvin_active).mean(skipna=True)),
    }


def temporal_metrics(state: xr.Dataset, group: str) -> xr.Dataset:
    """Tropics-pooled distribution by season or year, using gridpoint-day samples."""
    dims = ("time", "lat", "lon")
    grouped = lambda field: state[field].groupby(group).sum(dims)
    valid = grouped("valid")
    event = grouped("event")
    active_event_mask = state.event & state.kelvin_active
    inactive_event_mask = state.event & ~state.kelvin_active
    active_event = active_event_mask.groupby(group).sum(dims)
    inactive_event = inactive_event_mask.groupby(group).sum(dims)
    pr = state.precipitation
    return xr.Dataset(
        {
            "active_extreme_frequency_pct": 100 * safe_ratio(active_event, valid),
            "active_share_of_extremes_pct": 100 * safe_ratio(active_event, event),
            "inactive_share_of_extremes_pct": 100 * safe_ratio(inactive_event, event),
            "active_extreme_intensity_mm_day": pr.where(active_event_mask).groupby(group).mean(dims, skipna=True),
            "inactive_extreme_intensity_mm_day": pr.where(inactive_event_mask).groupby(group).mean(dims, skipna=True),
        }
    )


def plot_frequency_methods(metrics: xr.Dataset, output: Path) -> None:
    methods = list(metrics.threshold_method.values)
    fig, axes = plt.subplots(len(methods), 3, figsize=(13, 4.2 * len(methods)), constrained_layout=True, squeeze=False)
    for row, method in enumerate(methods):
        cntl = metrics.sel(threshold_method=method, experiment="CNTL").extreme_frequency_pct
        p4k = metrics.sel(threshold_method=method, experiment="P4K").extreme_frequency_pct
        difference = p4k - cntl
        absolute_limit = max(float(xr.concat([cntl, p4k], "case").quantile(0.99)), 1.0)
        diff_limit = max(float(np.abs(difference).quantile(0.99)), 0.05)
        for col, (field, title, cmap, vmin, vmax) in enumerate(
            [(cntl, "CNTL", "viridis", 0, absolute_limit), (p4k, "P4K", "viridis", 0, absolute_limit), (difference, "P4K − CNTL", "RdBu_r", -diff_limit, diff_limit)]
        ):
            image = field.plot.pcolormesh(ax=axes[row, col], x="lon", y="lat", cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False)
            axes[row, col].set_title(f"{method}: {title}")
            fig.colorbar(image, ax=axes[row, col], shrink=0.82, label="Extreme days / all days (%)")
    fig.suptitle("1. Gridpoint P99 extreme-precipitation frequency", fontsize=14)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_change(thresholds: xr.Dataset, output: Path) -> None:
    change = thresholds.p4k_P99_mm_day - thresholds.cntl_P99_mm_day
    limit = max(float(np.abs(change).quantile(0.99)), 1.0)
    fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
    image = change.plot.pcolormesh(ax=ax, x="lon", y="lat", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title("Change in local P99 threshold: P4K − CNTL")
    image.colorbar.set_label("mm day$^{-1}$")
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_phase_partition(summary: pd.DataFrame, output: Path) -> None:
    methods = list(summary.threshold_method.unique())
    fig, axes = plt.subplots(len(methods), 2, figsize=(10, 4.1 * len(methods)), constrained_layout=True, squeeze=False)
    for row, method in enumerate(methods):
        data = summary.query("threshold_method == @method").set_index("experiment").loc[["CNTL", "P4K"]]
        x = np.arange(2)
        ax = axes[row, 0]
        active = data.active_share_of_extremes_pct.to_numpy()
        inactive = data.inactive_share_of_extremes_pct.to_numpy()
        ax.bar(x, active, label="Kelvin active", color="#2166ac")
        ax.bar(x, inactive, bottom=active, label="Kelvin inactive", color="#bdbdbd")
        ax.set(xticks=x, xticklabels=["CNTL", "P4K"], ylim=(0, 100), ylabel="Share of all extreme gridpoint-days (%)", title=f"{method}: phase partition")
        ax.legend(frameon=False)
        ax = axes[row, 1]
        width = 0.36
        ax.bar(x - width / 2, data.active_extreme_intensity_mm_day, width, label="Kelvin active", color="#2166ac")
        ax.bar(x + width / 2, data.inactive_extreme_intensity_mm_day, width, label="Kelvin inactive", color="#bdbdbd")
        ax.set(xticks=x, xticklabels=["CNTL", "P4K"], ylabel="Mean extreme precipitation (mm day$^{-1}$)", title=f"{method}: intensity")
        ax.legend(frameon=False)
    fig.suptitle("2. Kelvin phase of extreme precipitation", fontsize=14)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_active_profiles(metrics: xr.Dataset, output: Path, method: str = "fixed_CNTL_P99") -> None:
    cntl = metrics.sel(threshold_method=method, experiment="CNTL")
    p4k = metrics.sel(threshold_method=method, experiment="P4K")
    specs = (("lat", "lon", "Zonal mean / latitude"), ("lon", "lat", "Meridional mean / longitude"))
    fields = (("active_extreme_frequency_pct", "Active-Kelvin extreme days / all days (%)"), ("active_extreme_intensity_mm_day", "Active-Kelvin extreme intensity (mm day$^{-1}$)"))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for row, (coord, average_dim, title) in enumerate(specs):
        for pair, (field, ylabel) in enumerate(fields):
            values = [cntl[field].mean(average_dim, skipna=True), p4k[field].mean(average_dim, skipna=True)]
            ax = axes[row, 2 * pair]
            ax.plot(cntl[coord], values[0], color="#2166ac", lw=2, label="CNTL")
            ax.plot(p4k[coord], values[1], color="#b2182b", lw=2, label="P4K")
            ax.set(title=title, xlabel=coord, ylabel=ylabel)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
            ax = axes[row, 2 * pair + 1]
            ax.plot(p4k[coord], values[1] - values[0], color="#333333", lw=2)
            ax.axhline(0, color="#777777", lw=0.8, ls="--")
            ax.set(title=f"P4K − CNTL: {title}", xlabel=coord, ylabel=ylabel)
            ax.grid(alpha=0.25)
    fig.suptitle("3a. Spatial distribution of active-Kelvin extreme days (fixed CNTL P99)", fontsize=14)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_temporal(metrics: xr.Dataset, coordinate: str, output: Path, title: str, method: str = "fixed_CNTL_P99") -> None:
    cntl = metrics.sel(threshold_method=method, experiment="CNTL")
    p4k = metrics.sel(threshold_method=method, experiment="P4K")
    if coordinate == "season":
        order = ["DJF", "MAM", "JJA", "SON"]
        cntl, p4k = cntl.sel(season=order), p4k.sel(season=order)
    x = np.arange(cntl.sizes[coordinate])
    labels = [str(v) for v in cntl[coordinate].values]
    fields = (("active_extreme_frequency_pct", "Active extreme days / all days (%)"), ("active_share_of_extremes_pct", "Active share of all extremes (%)"), ("active_extreme_intensity_mm_day", "Active extreme intensity (mm day$^{-1}$)"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), constrained_layout=True, sharex="col")
    for col, (field, ylabel) in enumerate(fields):
        axes[0, col].plot(x, cntl[field], color="#2166ac", marker="o", label="CNTL")
        axes[0, col].plot(x, p4k[field], color="#b2182b", marker="o", label="P4K")
        axes[0, col].set(title=field.replace("_", " "), ylabel=ylabel)
        axes[0, col].grid(alpha=0.25)
        axes[0, col].legend(frameon=False)
        axes[1, col].plot(x, p4k[field] - cntl[field], color="#333333", marker="o")
        axes[1, col].axhline(0, color="#777777", lw=0.8, ls="--")
        axes[1, col].set(xlabel=coordinate.capitalize(), ylabel=f"P4K − CNTL\n{ylabel}")
        axes[1, col].grid(alpha=0.25)
        for ax in axes[:, col]:
            ax.set_xticks(x, labels, rotation=45 if coordinate == "year" else 0)
    fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 < args.quantile < 1:
        raise ValueError("--quantile must be strictly between 0 and 1.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Process one experiment at a time.  The raw daily fields are large enough
    # that keeping CNTL, P4K, and two filtered-OLR fields resident together can
    # exceed the memory available to an interactive notebook kernel.
    spatial: list[xr.Dataset] = []
    seasonal: list[xr.Dataset] = []
    annual: list[xr.Dataset] = []
    summary_rows: list[dict[str, float | str]] = []

    print("Loading CNTL precipitation and Kelvin OLR...")
    cntl_pr = open_field(args.cntl_pr, args.pr_var, args) * args.pr_scale
    cntl_pr.attrs["units"] = "mm day-1"
    cntl_p99 = without_quantile_coordinate(cntl_pr.quantile(args.quantile, dim="time"))
    cntl_olr = None if kelvin_cache_path("cntl", args).exists() and not args.force_filter else open_field(args.cntl_olr, args.olr_var, args)
    cntl_kelvin = filtered_kelvin(cntl_olr, "cntl", args)
    del cntl_olr
    # CNTL has the same event mask under both definitions; retain both labels
    # in the files so the comparison remains explicit and self-contained.
    for method in ("relative_P99", "fixed_CNTL_P99"):
        state = phase_and_event_masks(cntl_pr, cntl_kelvin, cntl_p99, args)
        experiment = "CNTL"
        spatial.append(spatial_metrics(state).expand_dims(threshold_method=[method], experiment=[experiment]))
        seasonal.append(temporal_metrics(state, "time.season").expand_dims(threshold_method=[method], experiment=[experiment]))
        annual.append(temporal_metrics(state, "time.year").expand_dims(threshold_method=[method], experiment=[experiment]))
        summary_rows.append(pooled_summary(state, method, experiment))
    del state, cntl_pr, cntl_kelvin
    gc.collect()

    print("Loading P4K precipitation and Kelvin OLR...")
    p4k_pr = open_field(args.p4k_pr, args.pr_var, args) * args.pr_scale
    p4k_pr.attrs["units"] = "mm day-1"
    p4k_p99 = without_quantile_coordinate(p4k_pr.quantile(args.quantile, dim="time"))
    p4k_olr = None if kelvin_cache_path("p4k", args).exists() and not args.force_filter else open_field(args.p4k_olr, args.olr_var, args)
    p4k_kelvin = filtered_kelvin(p4k_olr, "p4k", args)
    del p4k_olr
    for method, threshold in (("relative_P99", p4k_p99), ("fixed_CNTL_P99", cntl_p99)):
        state = phase_and_event_masks(p4k_pr, p4k_kelvin, threshold, args)
        experiment = "P4K"
        spatial.append(spatial_metrics(state).expand_dims(threshold_method=[method], experiment=[experiment]))
        seasonal.append(temporal_metrics(state, "time.season").expand_dims(threshold_method=[method], experiment=[experiment]))
        annual.append(temporal_metrics(state, "time.year").expand_dims(threshold_method=[method], experiment=[experiment]))
        summary_rows.append(pooled_summary(state, method, experiment))
    del state, p4k_pr, p4k_kelvin
    gc.collect()

    thresholds = xr.Dataset({"cntl_P99_mm_day": cntl_p99, "p4k_P99_mm_day": p4k_p99})
    thresholds.to_netcdf(args.output_dir / "local_P99_thresholds.nc")

    spatial_all = xr.combine_by_coords(spatial)
    seasonal_all = xr.combine_by_coords(seasonal)
    annual_all = xr.combine_by_coords(annual)
    summary = pd.DataFrame(summary_rows)
    spatial_all.to_netcdf(args.output_dir / "spatial_extreme_kelvin_metrics.nc")
    seasonal_all.to_netcdf(args.output_dir / "seasonal_tropical_metrics.nc")
    annual_all.to_netcdf(args.output_dir / "annual_tropical_metrics.nc")
    summary.to_csv(args.output_dir / "tropical_phase_partition_summary.csv", index=False)

    plot_frequency_methods(spatial_all, args.output_dir / "01_frequency_threshold_definitions.png")
    plot_threshold_change(thresholds, args.output_dir / "01b_local_P99_threshold_change.png")
    plot_phase_partition(summary, args.output_dir / "02_kelvin_phase_partition.png")
    plot_active_profiles(spatial_all, args.output_dir / "03a_active_kelvin_spatial_profiles.png")
    plot_temporal(seasonal_all, "season", args.output_dir / "03b_active_kelvin_seasonal_distribution.png", "3b. Seasonal distribution (fixed CNTL P99)")
    plot_temporal(annual_all, "year", args.output_dir / "03c_active_kelvin_annual_distribution.png", "3c. Annual distribution (fixed CNTL P99)")

    (args.output_dir / "method.txt").write_text(
        "Primary comparison: fixed_CNTL_P99. CNTL gridpoint P99 thresholds are applied to both experiments.\n"
        "Supplementary comparison: relative_P99. Each experiment uses its own P99; its all-day frequency is approximately 1 % by definition.\n"
        "Kelvin active: -filtered OLR >= sigma times its local temporal standard deviation. Kelvin inactive means every other day (neutral plus suppressed), not only a suppressed phase.\n"
        "Tropical tables pool time-latitude-longitude gridpoint-day samples; they are not area-weighted rainfall totals.\n"
    )
    print(f"Wrote analysis to {args.output_dir}")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
