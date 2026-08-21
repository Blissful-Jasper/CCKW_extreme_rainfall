#!/usr/bin/env python3
"""Evaluate CNTL/P4K Kelvin-filtered precipitation activity with a 1 x std threshold."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/m301257_matplotlib")
os.environ.setdefault("PANDAS_USE_BOTTLENECK", "0")
os.environ.setdefault("PANDAS_USE_NUMEXPR", "0")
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
DATA_ROOT = BASE_DIR / "Kelvin_wave_response_warming_2026" / "processed_data_lat_30"
DEFAULT_HOV_CACHE = CODE_DIR / "figures" / "kelvin_wave_event_selection_sensitivity" / "cache"
SECONDS_PER_DAY = 86400.0

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from wave_tools.filters import CCKWFilter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter precipitation for Kelvin waves, select active positive signals with "
            "a std-based threshold, and compare CNTL/P4K intensity and occurrence."
        )
    )
    parser.add_argument(
        "--cntl-pr",
        type=Path,
        default=DATA_ROOT / "2d_layers" / "pr_cntl" / "pr_2deg_interp.nc",
    )
    parser.add_argument(
        "--p4k-pr",
        type=Path,
        default=DATA_ROOT / "2d_layers" / "pr_p4k" / "pr_2deg_interp.nc",
    )
    parser.add_argument("--var-name", default="pr")
    parser.add_argument("--output-dir", type=Path, default=CODE_DIR / "figures" / "kelvin_precip_active_signal")
    parser.add_argument("--hovmoller-cache-dir", type=Path, default=DEFAULT_HOV_CACHE)
    parser.add_argument("--filter-lat-min", type=float, default=-20.0)
    parser.add_argument("--filter-lat-max", type=float, default=20.0)
    parser.add_argument("--index-lat-min", type=float, default=-10.0)
    parser.add_argument("--index-lat-max", type=float, default=10.0)
    parser.add_argument("--threshold-factor", type=float, default=1.0)
    parser.add_argument(
        "--threshold-reference",
        choices=("cntl", "own"),
        default="cntl",
        help="Use CNTL std as the common threshold, or each experiment's own std.",
    )
    parser.add_argument(
        "--phase",
        choices=("positive", "absolute"),
        default="positive",
        help="Positive selects enhanced Kelvin precipitation anomalies; absolute selects both signs.",
    )
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--n-harm", type=int, default=3)
    parser.add_argument("--pr-scale", type=float, default=None)
    parser.add_argument("--force-filter", action="store_true")
    parser.add_argument("--min-duration-days", type=float, default=2.0)
    parser.add_argument("--min-lon-span-deg", type=float, default=0.0)
    parser.add_argument("--min-area-points", type=int, default=4)
    return parser.parse_args()


def lat_band_label(lat_min: float, lat_max: float) -> str:
    if abs(abs(lat_min) - abs(lat_max)) < 1.0e-6:
        width = abs(lat_max)
        if abs(width - round(width)) < 1.0e-6:
            return f"{int(round(width)):02d}S{int(round(width)):02d}N"
        value = f"{width:g}".replace(".", "p")
        return f"{value}S{value}N"
    return f"{lat_min:g}_{lat_max:g}".replace("-", "S").replace(".", "p")


def choose_pr_scale(da: xr.DataArray, fixed_scale: float | None) -> float:
    if fixed_scale is not None:
        return fixed_scale
    units = str(da.attrs.get("units", "")).lower()
    if "kg" in units and ("s-1" in units or "s**-1" in units or "/s" in units):
        return SECONDS_PER_DAY
    if units in {"m s-1", "m/s"}:
        return SECONDS_PER_DAY * 1000.0
    if "mm" in units and ("day" in units or "d-1" in units):
        return 1.0
    sample = da.isel(time=slice(0, min(30, da.sizes["time"]))).mean(skipna=True)
    return SECONDS_PER_DAY if float(sample.load()) < 0.1 else 1.0


def open_precip_mm_day(path: Path, var_name: str, scale: float | None) -> tuple[xr.DataArray, float]:
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path, decode_times=True) as ds:
        da = ds[var_name].sortby("lat").sortby("lon")
        factor = choose_pr_scale(da, scale)
        da = (da * factor).transpose("time", "lat", "lon")
        da = da.where(da >= 0.0)
        da.name = var_name
        da.attrs["units"] = "mm day-1"
        da = da.load()
    return da, factor


def open_single_dataarray(path: Path) -> xr.DataArray:
    ds = xr.open_dataset(path, decode_times=True)
    data_vars = list(ds.data_vars)
    if len(data_vars) != 1:
        raise ValueError(f"{path} contains multiple data variables: {data_vars}")
    return ds[data_vars[0]].load()


def fill_missing_for_filtering(field: xr.DataArray) -> xr.DataArray:
    filled = field
    if int(filled.isnull().sum().values) == 0:
        return filled
    filled = filled.interpolate_na(dim="time", method="linear", use_coordinate=False)
    if int(filled.isnull().sum().values) > 0:
        filled = filled.interpolate_na(dim="lon", method="nearest", use_coordinate=False)
    if int(filled.isnull().sum().values) > 0:
        filled = filled.interpolate_na(dim="lat", method="nearest", use_coordinate=False)
    if int(filled.isnull().sum().values) > 0:
        filled = filled.fillna(filled.mean("time"))
    if int(filled.isnull().sum().values) > 0:
        filled = filled.fillna(float(filled.mean().values))
    return filled


def run_kelvin_filter_hovmoller(experiment: str, precip: xr.DataArray, args: argparse.Namespace, cache_path: Path) -> xr.DataArray:
    print(f"Running Kelvin filter for {experiment}; this can take a few minutes.", flush=True)
    precip_for_filter = fill_missing_for_filtering(precip)
    wave_filter = CCKWFilter(
        ds=precip_for_filter,
        sel_dict={"lat": slice(args.filter_lat_min, args.filter_lat_max)},
        wave_name="kelvin",
        units="mm day-1",
        spd=1,
        n_workers=args.n_workers,
        verbose=True,
        n_harm=args.n_harm,
    )
    wave = wave_filter.process()
    hov = wave.sel(lat=slice(args.index_lat_min, args.index_lat_max)).mean("lat")
    hov.name = f"kelvin_filtered_pr_{experiment.lower()}_{lat_band_label(args.index_lat_min, args.index_lat_max)}_mean"
    hov.attrs.update(
        {
            "units": "mm/day",
            "experiment": experiment,
            "lat_band": f"{args.index_lat_min:g} to {args.index_lat_max:g}",
            "description": "Kelvin-filtered precipitation averaged over the selected equatorial latitude band",
        }
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    hov.to_netcdf(cache_path)
    return hov


def load_or_build_hovmoller(experiment: str, precip_path: Path, args: argparse.Namespace) -> tuple[xr.DataArray, float]:
    lat_label = lat_band_label(args.index_lat_min, args.index_lat_max)
    cache_name = f"kelvin_wave_hovmoller_{experiment.lower()}_{lat_label}.nc"
    preferred_cache = args.hovmoller_cache_dir / cache_name if args.hovmoller_cache_dir else None
    output_cache = args.output_dir / "cache" / cache_name

    if preferred_cache is not None and preferred_cache.exists() and not args.force_filter:
        print(f"Loading cached Hovmoller for {experiment}: {preferred_cache}", flush=True)
        return open_single_dataarray(preferred_cache), np.nan
    if output_cache.exists() and not args.force_filter:
        print(f"Loading cached Hovmoller for {experiment}: {output_cache}", flush=True)
        return open_single_dataarray(output_cache), np.nan

    precip, scale = open_precip_mm_day(precip_path, args.var_name, args.pr_scale)
    hov = run_kelvin_filter_hovmoller(experiment, precip, args, output_cache)
    return hov, scale


def signal_for_phase(hov: xr.DataArray, phase: str) -> xr.DataArray:
    if phase == "absolute":
        return np.abs(hov)
    return hov


def active_mask(hov: xr.DataArray, threshold: float, phase: str) -> xr.DataArray:
    signal = signal_for_phase(hov, phase)
    return signal >= threshold


def infer_dt_days(time_values: np.ndarray) -> float:
    if len(time_values) < 2:
        return 1.0
    time_index = pd.to_datetime(time_values)
    return float(np.median(np.diff(time_index) / pd.Timedelta(days=1)))


def time_string(value: object) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def extract_event_table(
    experiment: str,
    hov: xr.DataArray,
    mask: xr.DataArray,
    phase: str,
    min_duration_days: float,
    min_lon_span_deg: float,
    min_area_points: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from scipy import ndimage
    except ImportError:
        columns = [
            "experiment",
            "event_id",
            "start_time",
            "end_time",
            "duration_days",
            "lon_start_deg",
            "lon_end_deg",
            "lon_span_deg",
            "area_points",
            "mean_signal_mm_day",
            "peak_signal_mm_day",
            "passes_filter",
        ]
        empty = pd.DataFrame(columns=columns)
        return empty, empty

    bool_mask = np.asarray(mask.values, dtype=bool)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    labels, n_labels = ndimage.label(bool_mask, structure=structure)
    signal = np.asarray(signal_for_phase(hov, phase).values, dtype=np.float64)
    lon_values = np.asarray(hov.lon.values, dtype=np.float64)
    lon_step = float(np.median(np.abs(np.diff(lon_values)))) if lon_values.size > 1 else 0.0
    dt_days = infer_dt_days(hov.time.values)

    rows = []
    for raw_id in range(1, n_labels + 1):
        time_idx, lon_idx = np.where(labels == raw_id)
        if time_idx.size == 0:
            continue
        unique_time = np.unique(time_idx)
        unique_lon = np.unique(lon_idx)
        duration_days = float(unique_time.size * dt_days)
        lon_start = float(lon_values[unique_lon.min()])
        lon_end = float(lon_values[unique_lon.max()])
        lon_span = float(lon_end - lon_start + lon_step)
        area_points = int(time_idx.size)
        values = signal[time_idx, lon_idx]
        passes_filter = (
            duration_days >= min_duration_days
            and lon_span >= min_lon_span_deg
            and area_points >= min_area_points
        )
        rows.append(
            {
                "experiment": experiment,
                "event_id_raw": raw_id,
                "start_time": time_string(hov.time.values[unique_time.min()]),
                "end_time": time_string(hov.time.values[unique_time.max()]),
                "duration_days": duration_days,
                "lon_start_deg": lon_start,
                "lon_end_deg": lon_end,
                "lon_span_deg": lon_span,
                "area_points": area_points,
                "mean_signal_mm_day": float(np.nanmean(values)),
                "peak_signal_mm_day": float(np.nanmax(values)),
                "passes_filter": bool(passes_filter),
            }
        )

    all_events = pd.DataFrame(rows)
    filtered = all_events[all_events["passes_filter"]].copy() if not all_events.empty else all_events.copy()
    if not filtered.empty:
        filtered["event_id"] = np.arange(1, len(filtered) + 1)
    return all_events, filtered


def summarize_hovmoller(
    experiment: str,
    hov: xr.DataArray,
    common_threshold: float,
    self_threshold: float,
    phase: str,
    filtered_events: pd.DataFrame,
    raw_events: pd.DataFrame,
) -> dict[str, float | str]:
    signal = signal_for_phase(hov, phase)
    active_common = active_mask(hov, common_threshold, phase)
    active_self = active_mask(hov, self_threshold, phase)
    dt_days = infer_dt_days(hov.time.values)
    years = float(hov.sizes["time"] * dt_days / 365.25)
    active_days = active_common.any("lon")
    active_lon_count = active_common.sum("lon")
    active_lon_mean = active_lon_count.where(active_days).mean(skipna=True)

    return {
        "experiment": experiment,
        "kelvin_std_mm_day": float(hov.std(skipna=True)),
        "kelvin_mean_abs_mm_day": float(np.abs(hov).mean(skipna=True)),
        "kelvin_p95_signal_mm_day": float(signal.quantile(0.95, skipna=True)),
        "common_threshold_mm_day": common_threshold,
        "self_threshold_mm_day": self_threshold,
        "active_fraction_common_threshold": float(active_common.mean(skipna=True)),
        "active_fraction_self_threshold": float(active_self.mean(skipna=True)),
        "active_day_fraction_common_threshold": float(active_days.mean(skipna=True)),
        "mean_active_lon_count_per_active_day": float(active_lon_mean),
        "mean_signal_when_active_mm_day": float(signal.where(active_common).mean(skipna=True)),
        "p95_signal_when_active_mm_day": float(signal.where(active_common).quantile(0.95, skipna=True)),
        "peak_signal_mm_day": float(signal.max(skipna=True)),
        "raw_component_count": float(len(raw_events)),
        "event_count_filtered": float(len(filtered_events)),
        "event_frequency_per_year": float(len(filtered_events) / years) if years > 0 else np.nan,
        "years": years,
    }


def build_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "kelvin_std_mm_day",
        "kelvin_mean_abs_mm_day",
        "kelvin_p95_signal_mm_day",
        "active_fraction_common_threshold",
        "active_day_fraction_common_threshold",
        "mean_signal_when_active_mm_day",
        "p95_signal_when_active_mm_day",
        "peak_signal_mm_day",
        "event_count_filtered",
        "event_frequency_per_year",
    ]
    indexed = summary.set_index("experiment")
    rows = []
    for metric in metrics:
        cntl = float(indexed.loc["CNTL", metric])
        p4k = float(indexed.loc["P4K", metric])
        diff = p4k - cntl
        rel = np.nan if cntl == 0 or not np.isfinite(cntl) else 100.0 * diff / cntl
        rows.append(
            {
                "metric": metric,
                "cntl": cntl,
                "p4k": p4k,
                "difference_p4k_minus_cntl": diff,
                "relative_change_pct": rel,
            }
        )
    return pd.DataFrame(rows)


def plot_metric_bars(summary: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("kelvin_std_mm_day", "Std"),
        ("active_fraction_common_threshold", "Active fraction"),
        ("event_frequency_per_year", "Events yr$^{-1}$"),
        ("mean_signal_when_active_mm_day", "Active mean"),
    ]
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(13.5, 3.5))
    indexed = summary.set_index("experiment")
    for ax, (metric, label) in zip(axes, metrics):
        values = indexed.loc[["CNTL", "P4K"], metric].astype(float)
        ax.bar(values.index, values.values, color=[colors[x] for x in values.index], width=0.65)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Kelvin-filtered precipitation activity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_zonal_frequency(hovmollers: dict[str, xr.DataArray], thresholds: dict[str, float], phase: str, output_path: Path) -> None:
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for experiment, hov in hovmollers.items():
        freq = active_mask(hov, thresholds[experiment], phase).mean("time")
        ax.plot(hov.lon, freq, color=colors.get(experiment), lw=1.4, label=experiment)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Active fraction")
    ax.set_title("Zonal occurrence of active Kelvin precipitation signal")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def write_method_text(path: Path, args: argparse.Namespace, common_threshold: float) -> None:
    text = f"""Kelvin-filtered precipitation activity was evaluated from daily precipitation filtered with the CCKW Kelvin band and averaged over {args.index_lat_min:g} to {args.index_lat_max:g} degrees latitude. Active enhanced Kelvin precipitation was defined as filtered precipitation >= {args.threshold_factor:g} x std. The default comparison uses the CNTL std as a common threshold ({common_threshold:g} mm day-1), so P4K changes in frequency are measured against the same physical amplitude. Event counts are connected active regions in time-longitude space after filtering components shorter than {args.min_duration_days:g} days or smaller than {args.min_area_points:g} grid points.
"""
    path.write_text(text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    hovmollers: dict[str, xr.DataArray] = {}
    scales = {}
    for experiment, path in {"CNTL": args.cntl_pr, "P4K": args.p4k_pr}.items():
        hov, scale = load_or_build_hovmoller(experiment, path, args)
        hovmollers[experiment] = hov.sortby("lon").transpose("time", "lon").load()
        scales[experiment] = scale

    hovmollers["CNTL"], hovmollers["P4K"] = xr.align(hovmollers["CNTL"], hovmollers["P4K"], join="inner")
    stds = {experiment: float(hov.std(skipna=True)) for experiment, hov in hovmollers.items()}
    common_threshold = args.threshold_factor * stds["CNTL"]

    threshold_by_experiment = {}
    self_thresholds = {}
    for experiment in ("CNTL", "P4K"):
        self_thresholds[experiment] = args.threshold_factor * stds[experiment]
        threshold_by_experiment[experiment] = (
            self_thresholds[experiment] if args.threshold_reference == "own" else common_threshold
        )

    event_tables = []
    raw_event_tables = []
    summary_rows = []
    mask_vars = {}
    hov_vars = {}
    for experiment, hov in hovmollers.items():
        active = active_mask(hov, threshold_by_experiment[experiment], args.phase)
        raw_events, filtered_events = extract_event_table(
            experiment,
            hov,
            active,
            args.phase,
            args.min_duration_days,
            args.min_lon_span_deg,
            args.min_area_points,
        )
        raw_event_tables.append(raw_events)
        event_tables.append(filtered_events)
        summary_rows.append(
            summarize_hovmoller(
                experiment,
                hov,
                threshold_by_experiment[experiment],
                self_thresholds[experiment],
                args.phase,
                filtered_events,
                raw_events,
            )
        )
        hov_vars[f"{experiment.lower()}_kelvin_pr_hovmoller"] = hov
        mask_vars[f"{experiment.lower()}_active_mask"] = active.astype("int8")

    summary_df = pd.DataFrame(summary_rows)
    comparison_df = build_comparison(summary_df)
    event_df = pd.concat(event_tables, ignore_index=True) if event_tables else pd.DataFrame()
    raw_event_df = pd.concat(raw_event_tables, ignore_index=True) if raw_event_tables else pd.DataFrame()

    summary_csv = args.output_dir / "kelvin_precip_active_summary.csv"
    comparison_csv = args.output_dir / "kelvin_precip_active_comparison.csv"
    events_csv = args.output_dir / "kelvin_precip_active_events.csv"
    raw_events_csv = args.output_dir / "kelvin_precip_active_components_raw.csv"
    hov_nc = args.output_dir / "kelvin_precip_active_hovmoller_masks.nc"
    summary_df.to_csv(summary_csv, index=False)
    comparison_df.to_csv(comparison_csv, index=False)
    event_df.to_csv(events_csv, index=False)
    raw_event_df.to_csv(raw_events_csv, index=False)

    hov_ds = xr.Dataset({**hov_vars, **mask_vars})
    hov_ds.attrs.update(
        {
            "threshold_reference": args.threshold_reference,
            "threshold_factor": args.threshold_factor,
            "phase": args.phase,
            "common_cntl_threshold_mm_day": common_threshold,
            "cntl_pr": str(args.cntl_pr),
            "p4k_pr": str(args.p4k_pr),
            "cntl_scale_to_mm_day": scales["CNTL"],
            "p4k_scale_to_mm_day": scales["P4K"],
        }
    )
    hov_ds.to_netcdf(hov_nc)

    bars_png = args.output_dir / "kelvin_precip_active_metric_bars.png"
    zonal_png = args.output_dir / "kelvin_precip_active_zonal_frequency.png"
    plot_metric_bars(summary_df, bars_png)
    plot_zonal_frequency(hovmollers, threshold_by_experiment, args.phase, zonal_png)
    write_method_text(args.output_dir / "kelvin_precip_active_method.txt", args, common_threshold)

    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote comparison: {comparison_csv}")
    print(f"Wrote events: {events_csv}")
    print(f"Wrote Hovmoller/masks: {hov_nc}")
    print(f"Wrote figures: {bars_png}, {zonal_png}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
