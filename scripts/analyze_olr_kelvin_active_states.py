#!/usr/bin/env python3
"""Compare CNTL/P4K OLR-Kelvin active and inactive states.

The active state is defined from the convective phase of the OLR Kelvin signal:

    -olr_kelvin averaged over 10S-10N >= threshold_factor * std(CNTL)

The default threshold uses CNTL as a common physical-amplitude reference for
both CNTL and P4K, so frequency changes remain directly comparable.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("MPLCONFIGDIR", "/tmp/m301257_matplotlib")
os.environ.setdefault("PANDAS_USE_BOTTLENECK", "0")
os.environ.setdefault("PANDAS_USE_NUMEXPR", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


BASE_DIR = Path("/work/mh1498/m301257")
CODE_DIR = BASE_DIR / "code_extreme_event"
DATA_DIR = CODE_DIR / "data"
PROCESSED_DIR = BASE_DIR / "Kelvin_wave_response_warming_2026" / "processed_data_lat_30"
DEFAULT_CACHE_DIR = CODE_DIR / "outputs" / "warming_kelvin_precip_variability" / "cache"
DEFAULT_OUTPUT_DIR = CODE_DIR / "outputs" / "olr_kelvin_active_states"
SECONDS_PER_DAY = 86400.0

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from wave_tools.filters import CCKWFilter  # noqa: E402


FIELD_SPECS = {
    "pr": {
        "path_template": PROCESSED_DIR / "2d_layers" / "pr_{case}" / "pr_2deg_interp.nc",
        "var_name": "pr",
        "scale_attr": "pr_scale",
        "units": "mm day-1",
    },
    "ua850": {
        "path_template": DATA_DIR / "wind_850hpa_lat30" / "ua_850hpa_{case}_lat30.nc",
        "var_name": "ua",
        "scale_attr": None,
        "units": "m s-1",
    },
    "va850": {
        "path_template": DATA_DIR / "wind_850hpa_lat30" / "va_850hpa_{case}_lat30.nc",
        "var_name": "va",
        "scale_attr": None,
        "units": "m s-1",
    },
    "wa850": {
        "path_template": DATA_DIR / "omega_850hpa_lat30" / "wa_850hpa_{case}_lat30.nc",
        "var_name": "wa",
        "scale_attr": None,
        "units": "Pa s-1",
    },
    "hus850": {
        "path_template": DATA_DIR / "hus_850hpa_lat30" / "hus_850hpa_{case}_lat30.nc",
        "var_name": "hus",
        "scale_attr": None,
        "units": "kg kg-1",
    },
    "ta850": {
        "path_template": DATA_DIR / "temp_850hpa_lat30" / "ta_850hpa_{case}_lat30.nc",
        "var_name": "ta",
        "scale_attr": None,
        "units": "K",
    },
}


def temporary_output_path(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{os.getpid()}.{uuid4().hex}.tmp{path.suffix}")


def write_dataset(path: Path, dataset: xr.Dataset | xr.DataArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temporary_output_path(path)
    dataset.to_netcdf(tmp_path)
    tmp_path.replace(path)


def write_table(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temporary_output_path(path)
    table.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def write_text_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temporary_output_path(path)
    tmp_path.write_text(text)
    tmp_path.replace(path)


def save_figure(fig: plt.Figure, path: Path, **kwargs: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temporary_output_path(path)
    fig.savefig(tmp_path, **kwargs)
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use cached OLR-Kelvin signals to compare active and inactive "
            "Kelvin states in CNTL and P4K."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--threshold-factor", type=float, default=1.0)
    parser.add_argument("--index-lat-min", type=float, default=-10.0)
    parser.add_argument("--index-lat-max", type=float, default=10.0)
    parser.add_argument("--response-lat-min", type=float, default=-30.0)
    parser.add_argument("--response-lat-max", type=float, default=30.0)
    parser.add_argument("--filter-lat-min", type=float, default=-15.0)
    parser.add_argument("--filter-lat-max", type=float, default=15.0)
    parser.add_argument("--min-duration-days", type=float, default=2.0)
    parser.add_argument("--min-lon-span-deg", type=float, default=0.0)
    parser.add_argument("--min-area-points", type=int, default=4)
    parser.add_argument(
        "--extreme-quantiles",
        type=float,
        nargs="+",
        default=[0.95, 0.99],
        help="Local precipitation quantiles used to define original extreme precipitation.",
    )
    parser.add_argument("--pr-scale", type=float, default=SECONDS_PER_DAY)
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--n-harm", type=int, default=3)
    parser.add_argument("--force-filter", action="store_true")
    parser.add_argument("--skip-dynamics", action="store_true")
    parser.add_argument(
        "--quick-days",
        type=int,
        default=None,
        help="Use only the first N days after loading cached/filter output.",
    )
    return parser.parse_args()


def default_olr_path(case: str) -> Path:
    return PROCESSED_DIR / "2d_layers" / f"rlut_{case}" / "rlut_2deg_interp.nc"


def open_dataarray(path: Path, var_name: str | None = None) -> xr.DataArray:
    if not path.exists():
        raise FileNotFoundError(path)
    ds = xr.open_dataset(path, decode_times=True)
    if var_name is None:
        data_vars = list(ds.data_vars)
        if len(data_vars) != 1:
            raise ValueError(f"{path} contains multiple data variables: {data_vars}")
        var_name = data_vars[0]
    return ds[var_name]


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


def load_or_build_olr_kelvin(case: str, args: argparse.Namespace) -> xr.DataArray:
    cache_path = args.cache_dir / f"{case}_olr_kelvin.nc"
    if cache_path.exists() and not args.force_filter:
        kelvin = open_dataarray(cache_path, "olr_kelvin")
    else:
        print(f"Building OLR-Kelvin cache for {case}: {cache_path}", flush=True)
        olr = open_dataarray(default_olr_path(case), "rlut")
        olr = olr.sortby("lat").sortby("lon").sel(lat=slice(args.response_lat_min, args.response_lat_max))
        olr = olr.transpose("time", "lat", "lon").load()
        wave_filter = CCKWFilter(
            ds=fill_missing_for_filtering(olr),
            sel_dict={"lat": slice(args.filter_lat_min, args.filter_lat_max)},
            wave_name="kelvin",
            units=olr.attrs.get("units", "W m-2"),
            spd=1,
            n_workers=args.n_workers,
            verbose=True,
            n_harm=args.n_harm,
        )
        kelvin = wave_filter.process()
        kelvin.name = "olr_kelvin"
        kelvin.attrs["active_phase"] = "negative OLR Kelvin anomaly; use -olr_kelvin >= threshold"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(cache_path, kelvin)

    kelvin = kelvin.sortby("lat").sortby("lon").transpose("time", "lat", "lon")
    if args.quick_days is not None:
        kelvin = kelvin.isel(time=slice(0, args.quick_days))
    return kelvin.load()


def convective_proxy(olr_kelvin: xr.DataArray, args: argparse.Namespace) -> xr.DataArray:
    proxy = -olr_kelvin.sel(lat=slice(args.index_lat_min, args.index_lat_max)).mean("lat")
    proxy = proxy.transpose("time", "lon")
    proxy.name = "olr_kelvin_convective_proxy"
    proxy.attrs.update(
        {
            "units": olr_kelvin.attrs.get("units", "W m-2"),
            "description": "-OLR Kelvin anomaly averaged over the equatorial index latitude band",
            "index_lat_min": args.index_lat_min,
            "index_lat_max": args.index_lat_max,
        }
    )
    return proxy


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


def safe_float(value: xr.DataArray | np.ndarray | float) -> float:
    scalar = float(value)
    return scalar if np.isfinite(scalar) else np.nan


def safe_divide(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    return xr.where(denominator > 0, numerator / denominator, np.nan)


def quantile_label(quantile: float) -> str:
    return f"p{int(round(quantile * 100)):02d}"


def drop_quantile_coord(array: xr.DataArray) -> xr.DataArray:
    if "quantile" in array.coords:
        array = array.drop_vars("quantile")
    return array


def summarize_proxy(
    experiment: str,
    proxy: xr.DataArray,
    active: xr.DataArray,
    threshold: float,
    filtered_events: pd.DataFrame,
    raw_events: pd.DataFrame,
) -> dict[str, float | str]:
    dt_days = infer_dt_days(proxy.time.values)
    years = float(proxy.sizes["time"] * dt_days / 365.25)
    active_days = active.any("lon")
    inactive = ~active
    active_lon_count = active.sum("lon")
    active_lon_mean = active_lon_count.where(active_days).mean(skipna=True)

    return {
        "experiment": experiment,
        "threshold_w_m2": threshold,
        "threshold_reference": "CNTL common threshold",
        "threshold_factor": np.nan,
        "kelvin_std_w_m2": safe_float(proxy.std(skipna=True)),
        "kelvin_mean_w_m2": safe_float(proxy.mean(skipna=True)),
        "kelvin_mean_abs_w_m2": safe_float(np.abs(proxy).mean(skipna=True)),
        "kelvin_p95_w_m2": safe_float(proxy.quantile(0.95, skipna=True)),
        "active_fraction": safe_float(active.mean(skipna=True)),
        "inactive_fraction": safe_float(inactive.mean(skipna=True)),
        "active_day_fraction": safe_float(active_days.mean(skipna=True)),
        "mean_active_lon_count_per_active_day": safe_float(active_lon_mean),
        "mean_signal_when_active_w_m2": safe_float(proxy.where(active).mean(skipna=True)),
        "mean_signal_when_inactive_w_m2": safe_float(proxy.where(inactive).mean(skipna=True)),
        "p95_signal_when_active_w_m2": safe_float(proxy.where(active).quantile(0.95, skipna=True)),
        "peak_signal_w_m2": safe_float(proxy.max(skipna=True)),
        "raw_component_count": float(len(raw_events)),
        "event_count_filtered": float(len(filtered_events)),
        "event_frequency_per_year": float(len(filtered_events) / years) if years > 0 else np.nan,
        "years": years,
    }


def event_columns() -> list[str]:
    return [
        "experiment",
        "event_id",
        "event_id_raw",
        "start_time",
        "end_time",
        "duration_days",
        "lon_start_deg",
        "lon_end_deg",
        "lon_span_deg",
        "area_points",
        "mean_signal_w_m2",
        "peak_signal_w_m2",
        "propagation_speed_deg_day",
        "passes_filter",
    ]


def extract_event_table(
    experiment: str,
    proxy: xr.DataArray,
    active: xr.DataArray,
    min_duration_days: float,
    min_lon_span_deg: float,
    min_area_points: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from scipy import ndimage
    except ImportError:
        empty = pd.DataFrame(columns=event_columns())
        return empty, empty

    bool_mask = np.asarray(active.values, dtype=bool)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    labels, n_labels = ndimage.label(bool_mask, structure=structure)
    signal = np.asarray(proxy.values, dtype=np.float64)
    lon_values = np.asarray(proxy.lon.values, dtype=np.float64)
    lon_step = float(np.median(np.abs(np.diff(lon_values)))) if lon_values.size > 1 else 0.0
    dt_days = infer_dt_days(proxy.time.values)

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
        values = signal[time_idx, lon_idx]

        speed = np.nan
        if unique_time.size > 1:
            mean_lon_by_time = []
            time_day_by_time = []
            for ti in unique_time:
                subset = lon_idx[time_idx == ti]
                mean_lon_by_time.append(float(lon_values[subset].mean()))
                time_day_by_time.append(float(ti * dt_days))
            if len(np.unique(time_day_by_time)) > 1:
                speed = float(np.polyfit(time_day_by_time, mean_lon_by_time, 1)[0])

        passes_filter = (
            duration_days >= min_duration_days
            and lon_span >= min_lon_span_deg
            and int(time_idx.size) >= min_area_points
        )
        rows.append(
            {
                "experiment": experiment,
                "event_id": np.nan,
                "event_id_raw": raw_id,
                "start_time": time_string(proxy.time.values[unique_time.min()]),
                "end_time": time_string(proxy.time.values[unique_time.max()]),
                "duration_days": duration_days,
                "lon_start_deg": lon_start,
                "lon_end_deg": lon_end,
                "lon_span_deg": lon_span,
                "area_points": int(time_idx.size),
                "mean_signal_w_m2": float(np.nanmean(values)),
                "peak_signal_w_m2": float(np.nanmax(values)),
                "propagation_speed_deg_day": speed,
                "passes_filter": bool(passes_filter),
            }
        )

    raw_events = pd.DataFrame(rows, columns=event_columns())
    filtered = raw_events[raw_events["passes_filter"]].copy() if not raw_events.empty else raw_events.copy()
    if not filtered.empty:
        filtered["event_id"] = np.arange(1, len(filtered) + 1)
    return raw_events, filtered


def build_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "kelvin_std_w_m2",
        "kelvin_mean_abs_w_m2",
        "kelvin_p95_w_m2",
        "active_fraction",
        "active_day_fraction",
        "mean_signal_when_active_w_m2",
        "p95_signal_when_active_w_m2",
        "peak_signal_w_m2",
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


def field_path(label: str, case: str) -> Path:
    return Path(str(FIELD_SPECS[label]["path_template"]).format(case=case))


def open_composite_field(label: str, case: str, args: argparse.Namespace) -> xr.DataArray:
    spec = FIELD_SPECS[label]
    path = field_path(label, case)
    da = open_dataarray(path, str(spec["var_name"]))
    da = da.sortby("lat").sortby("lon").sel(lat=slice(args.response_lat_min, args.response_lat_max))
    da = da.transpose("time", "lat", "lon")
    if args.quick_days is not None:
        da = da.isel(time=slice(0, args.quick_days))
    if spec["scale_attr"] is not None:
        da = da * float(getattr(args, str(spec["scale_attr"])))
    da.name = label
    da.attrs["units"] = str(spec["units"])
    if label == "pr":
        da = da.where(da >= 0.0)
    return da.load()


def align_active_to_field(active: xr.DataArray, field: xr.DataArray) -> xr.DataArray:
    active_for_field = active
    if not np.array_equal(active_for_field.lon.values, field.lon.values):
        active_for_field = active_for_field.sel(lon=field.lon, method="nearest")
    active_for_field, field_aligned = xr.align(active_for_field, field, join="inner")
    return active_for_field.broadcast_like(field_aligned)


def daily_anomaly(field: xr.DataArray) -> xr.DataArray:
    climatology = field.groupby("time.dayofyear").mean("time")
    return field.groupby("time.dayofyear") - climatology


def build_composites(args: argparse.Namespace, actives: dict[str, xr.DataArray]) -> tuple[xr.Dataset, pd.DataFrame]:
    output_vars: dict[str, xr.DataArray] = {}
    summary_rows = []

    for case_label, case in {"CNTL": "cntl", "P4K": "p4k"}.items():
        for field_label in FIELD_SPECS:
            path = field_path(field_label, case)
            if not path.exists():
                print(f"Skipping missing field for {case_label} {field_label}: {path}", flush=True)
                continue

            field = open_composite_field(field_label, case, args)
            active_3d = align_active_to_field(actives[case_label], field)
            field = field.sel(time=active_3d.time, lat=active_3d.lat, lon=active_3d.lon)
            anomaly = daily_anomaly(field)
            inactive_3d = ~active_3d

            active_mean = anomaly.where(active_3d).mean("time")
            inactive_mean = anomaly.where(inactive_3d).mean("time")
            difference = active_mean - inactive_mean

            prefix = f"{case}_{field_label}"
            active_mean.name = f"{prefix}_active_mean"
            inactive_mean.name = f"{prefix}_inactive_mean"
            difference.name = f"{prefix}_active_minus_inactive"
            output_vars[active_mean.name] = active_mean
            output_vars[inactive_mean.name] = inactive_mean
            output_vars[difference.name] = difference

            summary_rows.extend(
                [
                    {
                        "experiment": case_label,
                        "field": field_label,
                        "metric": "active_mean_domain_average",
                        "value": float(active_mean.mean(skipna=True)),
                    },
                    {
                        "experiment": case_label,
                        "field": field_label,
                        "metric": "inactive_mean_domain_average",
                        "value": float(inactive_mean.mean(skipna=True)),
                    },
                    {
                        "experiment": case_label,
                        "field": field_label,
                        "metric": "active_minus_inactive_domain_average",
                        "value": float(difference.mean(skipna=True)),
                    },
                ]
            )

    ds = xr.Dataset(output_vars)
    for field_label in FIELD_SPECS:
        cntl_key = f"cntl_{field_label}_active_minus_inactive"
        p4k_key = f"p4k_{field_label}_active_minus_inactive"
        if cntl_key not in ds or p4k_key not in ds:
            continue
        for suffix in ("active_mean", "inactive_mean", "active_minus_inactive"):
            cntl_var = ds[f"cntl_{field_label}_{suffix}"]
            p4k_var = ds[f"p4k_{field_label}_{suffix}"]
            cntl_var, p4k_var = xr.align(cntl_var, p4k_var, join="inner")
            diff = p4k_var - cntl_var
            diff.name = f"p4k_minus_cntl_{field_label}_{suffix}"
            ds[diff.name] = diff
            summary_rows.append(
                {
                    "experiment": "P4K-CNTL",
                    "field": field_label,
                    "metric": f"{suffix}_domain_average",
                    "value": float(diff.mean(skipna=True)),
                }
            )

    return ds, pd.DataFrame(summary_rows)


def scalar_extreme_association_metrics(
    mask_extreme: xr.DataArray,
    active_3d: xr.DataArray,
) -> dict[str, float | int]:
    inactive_3d = ~active_3d
    associated = mask_extreme & active_3d
    inactive_extreme = mask_extreme & inactive_3d

    n_extreme = mask_extreme.sum()
    n_active_extreme = associated.sum()
    n_active_points = active_3d.sum()
    n_inactive_points = inactive_3d.sum()

    fraction = n_active_extreme / n_extreme
    p_extreme_active = n_active_extreme / n_active_points
    p_extreme_inactive = inactive_extreme.sum() / n_inactive_points
    risk_ratio = p_extreme_active / p_extreme_inactive

    return {
        "fraction_extreme_with_active_kelvin": safe_float(fraction),
        "fraction_extreme_without_active_kelvin": safe_float(1.0 - fraction),
        "p_extreme_given_active_kelvin": safe_float(p_extreme_active),
        "p_extreme_given_inactive_kelvin": safe_float(p_extreme_inactive),
        "risk_ratio_active_vs_inactive": safe_float(risk_ratio),
        "n_extreme_gridpoints": int(n_extreme),
        "n_active_kelvin_extreme_gridpoints": int(n_active_extreme),
        "n_active_kelvin_gridpoints": int(n_active_points),
        "n_inactive_kelvin_gridpoints": int(n_inactive_points),
    }


def spatial_extreme_association_metrics(
    prefix: str,
    mask_extreme: xr.DataArray,
    active_3d: xr.DataArray,
) -> dict[str, xr.DataArray]:
    inactive_3d = ~active_3d
    associated = mask_extreme & active_3d
    inactive_extreme = mask_extreme & inactive_3d

    extreme_count = mask_extreme.sum("time")
    active_extreme_count = associated.sum("time")
    p_active = safe_divide(active_extreme_count, active_3d.sum("time"))
    p_inactive = safe_divide(inactive_extreme.sum("time"), inactive_3d.sum("time"))
    fraction_xy = safe_divide(active_extreme_count, extreme_count)

    return {
        f"{prefix}_extreme_count_xy": extreme_count,
        f"{prefix}_active_kelvin_extreme_count_xy": active_extreme_count,
        f"{prefix}_fraction_extreme_with_active_kelvin_xy": fraction_xy,
        f"{prefix}_p_extreme_given_active_kelvin_xy": p_active,
        f"{prefix}_p_extreme_given_inactive_kelvin_xy": p_inactive,
        f"{prefix}_risk_ratio_active_vs_inactive_xy": p_active / p_inactive,
    }


def build_extreme_precip_association(
    args: argparse.Namespace,
    actives: dict[str, xr.DataArray],
) -> tuple[pd.DataFrame, pd.DataFrame, xr.Dataset]:
    """Relate OLR-Kelvin active locations to original precipitation extremes.

    Kelvin activity is defined only from RLUT/OLR. Precipitation is used only
    here as the unfiltered field for local P95/P99 extreme masks.
    """

    rows = []
    map_vars: dict[str, xr.DataArray] = {}

    for case_label, case in {"CNTL": "cntl", "P4K": "p4k"}.items():
        precip = open_composite_field("pr", case, args)
        active_3d = align_active_to_field(actives[case_label], precip)
        precip = precip.sel(time=active_3d.time, lat=active_3d.lat, lon=active_3d.lon)

        for quantile in args.extreme_quantiles:
            qlabel = quantile_label(quantile)
            threshold = drop_quantile_coord(precip.quantile(quantile, dim="time"))
            threshold.name = f"{case}_{qlabel}_pr_threshold"
            mask_extreme = precip >= threshold
            metrics = scalar_extreme_association_metrics(mask_extreme, active_3d)

            rows.append(
                {
                    "experiment": case_label,
                    "extreme_quantile": quantile,
                    "extreme_label": qlabel,
                    "kelvin_source_variable": "rlut",
                    "precip_source_variable": "pr",
                    "kelvin_definition": "-rlut Kelvin filtered signal averaged over index latitude band",
                    **metrics,
                }
            )

            prefix = f"{case}_{qlabel}"
            map_vars[threshold.name] = threshold
            map_vars.update(spatial_extreme_association_metrics(prefix, mask_extreme, active_3d))

    association = pd.DataFrame(rows)
    comparison_rows = []
    metrics_to_compare = [
        "fraction_extreme_with_active_kelvin",
        "p_extreme_given_active_kelvin",
        "p_extreme_given_inactive_kelvin",
        "risk_ratio_active_vs_inactive",
        "n_extreme_gridpoints",
        "n_active_kelvin_extreme_gridpoints",
    ]
    for qlabel, group in association.groupby("extreme_label", sort=False):
        indexed = group.set_index("experiment")
        for metric in metrics_to_compare:
            cntl = float(indexed.loc["CNTL", metric])
            p4k = float(indexed.loc["P4K", metric])
            diff = p4k - cntl
            rel = np.nan if cntl == 0 or not np.isfinite(cntl) else 100.0 * diff / cntl
            comparison_rows.append(
                {
                    "extreme_label": qlabel,
                    "metric": metric,
                    "cntl": cntl,
                    "p4k": p4k,
                    "difference_p4k_minus_cntl": diff,
                    "relative_change_pct": rel,
                }
            )

    maps = xr.Dataset(map_vars)
    maps.attrs.update(
        {
            "kelvin_source_variable": "rlut",
            "precip_source_variable": "pr",
            "active_kelvin_definition": "-rlut Kelvin filtered signal averaged over index latitude band >= common CNTL threshold",
            "extreme_precip_definition": "original precipitation >= local time quantile at each lat-lon grid point",
        }
    )
    return association, pd.DataFrame(comparison_rows), maps


def plot_extreme_association(association: pd.DataFrame, output_path: Path) -> None:
    if association.empty:
        return
    labels = sorted(association["extreme_label"].unique())
    x = np.arange(len(labels))
    width = 0.36
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for offset, experiment in [(-width / 2, "CNTL"), (width / 2, "P4K")]:
        subset = association.set_index(["experiment", "extreme_label"])
        frac_values = [subset.loc[(experiment, label), "fraction_extreme_with_active_kelvin"] for label in labels]
        risk_values = [subset.loc[(experiment, label), "risk_ratio_active_vs_inactive"] for label in labels]
        axes[0].bar(x + offset, frac_values, width=width, label=experiment, color=colors[experiment])
        axes[1].bar(x + offset, risk_values, width=width, label=experiment, color=colors[experiment])

    axes[0].set_title("Extreme PR with active Kelvin")
    axes[0].set_ylabel("Fraction of PR extremes")
    axes[1].set_title("Extreme PR risk ratio")
    axes[1].set_ylabel("P(extreme|active) / P(extreme|inactive)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([label.upper() for label in labels])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Original precipitation extremes associated with OLR-Kelvin activity")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def write_masks_dataset(
    path: Path,
    proxies: dict[str, xr.DataArray],
    actives: dict[str, xr.DataArray],
    threshold: float,
    args: argparse.Namespace,
) -> None:
    variables: dict[str, xr.DataArray] = {}
    for case_label, proxy in proxies.items():
        key = case_label.lower()
        variables[f"{key}_convective_proxy"] = proxy
        variables[f"{key}_active_mask"] = actives[case_label].astype("int8")
        variables[f"{key}_zonal_active_frequency"] = actives[case_label].mean("time")

    ds = xr.Dataset(variables)
    ds.attrs.update(
        {
            "active_definition": "-olr_kelvin averaged over index lat band >= threshold",
            "threshold_reference": "CNTL",
            "threshold_factor": args.threshold_factor,
            "common_threshold_w_m2": threshold,
            "index_lat_min": args.index_lat_min,
            "index_lat_max": args.index_lat_max,
        }
    )
    write_dataset(path, ds)


def plot_metric_bars(summary: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("kelvin_std_w_m2", "Std"),
        ("active_fraction", "Active fraction"),
        ("event_frequency_per_year", "Events yr$^{-1}$"),
        ("mean_signal_when_active_w_m2", "Active mean"),
    ]
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(13.5, 3.5))
    indexed = summary.set_index("experiment")
    for ax, (metric, label) in zip(axes, metrics):
        values = indexed.loc[["CNTL", "P4K"], metric].astype(float)
        ax.bar(values.index, values.values, color=[colors[x] for x in values.index], width=0.65)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("OLR-Kelvin active-state metrics")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def plot_zonal_frequency(actives: dict[str, xr.DataArray], output_path: Path) -> None:
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for case_label, active in actives.items():
        freq = active.mean("time")
        ax.plot(freq.lon, freq, lw=1.5, label=case_label, color=colors.get(case_label))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Active fraction")
    ax.set_title("Zonal occurrence of active OLR-Kelvin convection")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def time_tick_labels(times: np.ndarray, n_ticks: int = 6) -> tuple[np.ndarray, list[str]]:
    positions = np.linspace(0, len(times) - 1, min(n_ticks, len(times)), dtype=int)
    labels = [time_string(times[pos]) for pos in positions]
    return positions, labels


def plot_hovmoller(
    proxies: dict[str, xr.DataArray],
    actives: dict[str, xr.DataArray],
    threshold: float,
    output_path: Path,
) -> None:
    combined = xr.concat([proxy for proxy in proxies.values()], dim="experiment")
    limit = float(np.nanpercentile(np.abs(combined.values), 98))
    if not np.isfinite(limit) or limit == 0:
        limit = threshold

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for ax, case_label in zip(axes, ["CNTL", "P4K"]):
        proxy = proxies[case_label]
        active = actives[case_label]
        y = np.arange(proxy.sizes["time"])
        mesh = ax.pcolormesh(proxy.lon, y, proxy.values, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
        ax.contour(proxy.lon, y, active.values.astype(float), levels=[0.5], colors="k", linewidths=0.25)
        ticks, labels = time_tick_labels(proxy.time.values)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set_ylabel(case_label)
        ax.grid(alpha=0.18)
    axes[-1].set_xlabel("Longitude")
    fig.colorbar(mesh, ax=axes, orientation="vertical", shrink=0.85, label="-OLR Kelvin (W m$^{-2}$)")
    fig.suptitle(f"OLR-Kelvin convective proxy; active threshold = {threshold:.3g} W m$^{{-2}}$")
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_composite_maps(ds: xr.Dataset, output_path: Path) -> None:
    fields = [field for field in FIELD_SPECS if f"cntl_{field}_active_minus_inactive" in ds]
    if not fields:
        return
    labels = ["CNTL", "P4K", "P4K-CNTL"]
    prefixes = ["cntl", "p4k", "p4k_minus_cntl"]
    n_rows = len(fields)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.2, 2.45 * n_rows), squeeze=False)

    for row, field in enumerate(fields):
        arrays = []
        for prefix in prefixes:
            name = f"{prefix}_{field}_active_minus_inactive"
            arrays.append(ds[name] if name in ds else None)
        finite_values = np.concatenate([np.ravel(array.values[np.isfinite(array.values)]) for array in arrays if array is not None])
        if finite_values.size == 0:
            vmax = 1.0
        else:
            vmax = float(np.nanpercentile(np.abs(finite_values), 98))
            if not np.isfinite(vmax) or vmax == 0:
                vmax = float(np.nanmax(np.abs(finite_values))) or 1.0
        for col, (label, array) in enumerate(zip(labels, arrays)):
            ax = axes[row, col]
            if array is None:
                ax.axis("off")
                continue
            mesh = ax.pcolormesh(array.lon, array.lat, array, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
            ax.set_title(f"{label} {field}")
            ax.set_xlabel("Lon")
            ax.set_ylabel("Lat")
            ax.grid(alpha=0.2)
            fig.colorbar(mesh, ax=ax, shrink=0.8)
    fig.suptitle("Active minus inactive daily-anomaly composites")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def write_method_text(path: Path, args: argparse.Namespace, threshold: float) -> None:
    text = (
        "OLR-Kelvin active states are defined from the convective proxy "
        f"-olr_kelvin averaged over {args.index_lat_min:g} to {args.index_lat_max:g} latitude. "
        f"The active threshold is {args.threshold_factor:g} times the CNTL standard deviation "
        f"({threshold:g} W m-2), applied to both CNTL and P4K. Inactive states are all "
        "time-longitude points below this common threshold. Composites use daily anomalies "
        "relative to each experiment's own day-of-year climatology. Extreme-precipitation "
        "association metrics use original, unfiltered pr only: local pr quantile masks are "
        "overlapped with the RLUT-defined active Kelvin mask."
    )
    write_text_file(path, text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    proxies: dict[str, xr.DataArray] = {}
    for case_label, case in {"CNTL": "cntl", "P4K": "p4k"}.items():
        kelvin = load_or_build_olr_kelvin(case, args)
        proxies[case_label] = convective_proxy(kelvin, args)

    proxies["CNTL"], proxies["P4K"] = xr.align(proxies["CNTL"], proxies["P4K"], join="inner")
    threshold = args.threshold_factor * float(proxies["CNTL"].std(skipna=True))
    actives = {case_label: proxy >= threshold for case_label, proxy in proxies.items()}

    summary_rows = []
    raw_event_tables = []
    event_tables = []
    for case_label in ["CNTL", "P4K"]:
        raw_events, filtered_events = extract_event_table(
            case_label,
            proxies[case_label],
            actives[case_label],
            args.min_duration_days,
            args.min_lon_span_deg,
            args.min_area_points,
        )
        raw_event_tables.append(raw_events)
        event_tables.append(filtered_events)
        row = summarize_proxy(case_label, proxies[case_label], actives[case_label], threshold, filtered_events, raw_events)
        row["threshold_factor"] = args.threshold_factor
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    comparison_df = build_comparison(summary_df)
    events_df = pd.concat(event_tables, ignore_index=True) if event_tables else pd.DataFrame(columns=event_columns())
    raw_events_df = pd.concat(raw_event_tables, ignore_index=True) if raw_event_tables else pd.DataFrame(columns=event_columns())

    summary_csv = args.output_dir / "summary.csv"
    comparison_csv = args.output_dir / "comparison.csv"
    events_csv = args.output_dir / "events.csv"
    raw_events_csv = args.output_dir / "events_raw_components.csv"
    masks_nc = args.output_dir / "active_masks_and_indices.nc"
    association_csv = args.output_dir / "extreme_kelvin_association.csv"
    association_comparison_csv = args.output_dir / "extreme_kelvin_association_comparison.csv"
    association_maps_nc = args.output_dir / "extreme_kelvin_association_maps.nc"
    write_table(summary_csv, summary_df)
    write_table(comparison_csv, comparison_df)
    write_table(events_csv, events_df)
    write_table(raw_events_csv, raw_events_df)
    write_masks_dataset(masks_nc, proxies, actives, threshold, args)

    association_df, association_comparison_df, association_maps = build_extreme_precip_association(args, actives)
    write_table(association_csv, association_df)
    write_table(association_comparison_csv, association_comparison_df)
    write_dataset(association_maps_nc, association_maps)

    plot_metric_bars(summary_df, args.output_dir / "metric_bars.png")
    plot_zonal_frequency(actives, args.output_dir / "zonal_active_frequency.png")
    plot_hovmoller(proxies, actives, threshold, args.output_dir / "hovmoller_active_states.png")
    plot_extreme_association(association_df, args.output_dir / "extreme_kelvin_association.png")
    write_method_text(args.output_dir / "method.txt", args, threshold)

    if not args.skip_dynamics:
        composites, composite_summary = build_composites(args, actives)
        composites.attrs.update(
            {
                "active_definition": "-olr_kelvin averaged over index lat band >= common CNTL threshold",
                "common_threshold_w_m2": threshold,
                "threshold_factor": args.threshold_factor,
            }
        )
        composites_nc = args.output_dir / "active_inactive_composites.nc"
        write_dataset(composites_nc, composites)
        write_table(args.output_dir / "composite_summary.csv", composite_summary)
        plot_composite_maps(composites, args.output_dir / "active_minus_inactive_composites.png")
        print(f"Wrote composites: {composites_nc}")

    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote comparison: {comparison_csv}")
    print(f"Wrote events: {events_csv}")
    print(f"Wrote masks and indices: {masks_nc}")
    print(f"Wrote extreme-precip/Kelvin association: {association_csv}")
    print(f"Wrote extreme-precip/Kelvin association comparison: {association_comparison_csv}")
    print(f"Wrote extreme-precip/Kelvin association maps: {association_maps_nc}")
    print(comparison_df.to_string(index=False))
    print(association_comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
