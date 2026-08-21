#!/usr/bin/env python3
"""Diagnose 2-90 day precipitation variability and extreme-rainfall changes.

The intraseasonal precipitation signal is defined from original precipitation:

    pr -> mm day-1 -> remove daily climatology -> 2-90 day FFT bandpass

Extreme-frequency changes use CNTL local precipitation thresholds by default,
so P4K frequencies answer how often P4K exceeds the historical/local CNTL
extreme threshold.
"""

from __future__ import annotations

import argparse
import os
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
DATA_ROOT = BASE_DIR / "Kelvin_wave_response_warming_2026" / "processed_data_lat_30"
DEFAULT_CACHE_DIR = CODE_DIR / "outputs" / "warming_kelvin_precip_variability" / "cache"
DEFAULT_OUTPUT_DIR = CODE_DIR / "outputs" / "intraseasonal_precip_extremes"
DEFAULT_MASK_PATH = DATA_ROOT / "2d_layers" / "mask_cntl" / "cell_sea_land_mask_2deg.nc"
SECONDS_PER_DAY = 86400.0
EARTH_RADIUS_M = 6.371e6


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


def save_figure(fig: plt.Figure, path: Path, **kwargs: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temporary_output_path(path)
    fig.savefig(tmp_path, **kwargs)
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare 2-90 day precipitation variance, extreme intensity/frequency, "
            "extreme-day decomposition, and active-phase conditional probabilities."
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
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mask-path", type=Path, default=DEFAULT_MASK_PATH)
    parser.add_argument("--lat-min", type=float, default=-30.0)
    parser.add_argument("--lat-max", type=float, default=30.0)
    parser.add_argument("--lon-min", type=float, default=0.0)
    parser.add_argument("--lon-max", type=float, default=360.0)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.99, 0.999])
    parser.add_argument("--warming-k", type=float, default=4.0)
    parser.add_argument("--band-min-period", type=float, default=2.0)
    parser.add_argument("--band-max-period", type=float, default=90.0)
    parser.add_argument("--active-threshold-factor", type=float, default=1.0)
    parser.add_argument("--pr-scale", type=float, default=None)
    parser.add_argument("--quick-days", type=int, default=None)
    parser.add_argument("--force-bandpass", action="store_true")
    return parser.parse_args()


def coord_name(obj: xr.DataArray, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in obj.coords or name in obj.dims:
            return name
    raise KeyError(f"Could not find coordinate among {candidates}")


def subset_region(
    da: xr.DataArray,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
) -> xr.DataArray:
    lat_name = coord_name(da, ("lat", "latitude", "y"))
    lon_name = coord_name(da, ("lon", "longitude", "x"))
    da = da.sortby(lat_name).sortby(lon_name)

    lon_values = da[lon_name]
    if float(lon_values.max()) > 180.0 and lon_min < 0.0:
        lon_min = lon_min % 360.0
        lon_max = lon_max % 360.0

    lat_slice = slice(min(lat_min, lat_max), max(lat_min, lat_max))
    if lon_min <= lon_max:
        return da.sel({lat_name: lat_slice, lon_name: slice(lon_min, lon_max)})

    left = da.sel({lat_name: lat_slice, lon_name: slice(lon_min, float(lon_values.max()))})
    right = da.sel({lat_name: lat_slice, lon_name: slice(float(lon_values.min()), lon_max)})
    return xr.concat([left, right], dim=lon_name)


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


def open_precip_mm_day(path: Path, case: str, args: argparse.Namespace) -> tuple[xr.DataArray, float]:
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path, decode_times=True) as ds:
        da = subset_region(ds[args.var_name], args.lon_min, args.lon_max, args.lat_min, args.lat_max)
        if args.quick_days is not None:
            da = da.isel(time=slice(0, args.quick_days))
        scale = choose_pr_scale(da, args.pr_scale)
        da = (da * scale).transpose("time", "lat", "lon")
        da = da.where(da >= 0.0)
        da = da.astype("float32").load()
    da.name = f"{case}_pr"
    da.attrs.update({"units": "mm day-1", "precip_scale_factor": scale})
    return da, scale


def daily_climatology(precip: xr.DataArray) -> xr.DataArray:
    clim = precip.groupby("time.dayofyear").mean("time")
    clim.name = "daily_climatology"
    return clim


def broadcast_daily_climatology(climatology: xr.DataArray, time: xr.DataArray) -> xr.DataArray:
    dayofyear = xr.DataArray(time.dt.dayofyear.data, dims=("time",), coords={"time": time})
    seasonal = climatology.sel(dayofyear=dayofyear)
    if "dayofyear" in seasonal.coords:
        seasonal = seasonal.drop_vars("dayofyear")
    return seasonal.transpose("time", "lat", "lon")


def fft_filter(
    da: xr.DataArray,
    keep_mask: np.ndarray,
    output_name: str,
    attrs: dict[str, object] | None = None,
) -> xr.DataArray:
    axis = da.get_axis_num("time")
    values = np.asarray(da.values, dtype=np.float64)
    fft_values = np.fft.rfft(values, axis=axis)
    remove_mask = ~keep_mask
    slices = [slice(None)] * fft_values.ndim
    slices[axis] = remove_mask
    fft_values[tuple(slices)] = 0.0
    filtered = np.fft.irfft(fft_values, n=da.sizes["time"], axis=axis).real
    out = xr.DataArray(
        filtered.astype("float32"),
        coords=da.coords,
        dims=da.dims,
        name=output_name,
        attrs=attrs or {},
    )
    return out


def bandpass_fft(da: xr.DataArray, min_period: float, max_period: float) -> xr.DataArray:
    freqs = np.fft.rfftfreq(da.sizes["time"], d=1.0)
    low_freq = 1.0 / max_period
    high_freq = 1.0 / min_period
    keep = (freqs >= low_freq) & (freqs <= high_freq)
    keep[0] = False
    return fft_filter(
        da,
        keep,
        "pr_2_90",
        {
            "units": "mm day-1",
            "filter": "2-90 day FFT bandpass after daily climatology removal",
            "min_period_days": min_period,
            "max_period_days": max_period,
        },
    )


def lowpass_fft(da: xr.DataArray, min_period: float) -> xr.DataArray:
    freqs = np.fft.rfftfreq(da.sizes["time"], d=1.0)
    keep = freqs <= (1.0 / min_period)
    return fft_filter(
        da,
        keep,
        "pr_gt_90",
        {
            "units": "mm day-1",
            "filter": ">90 day FFT lowpass after daily climatology removal",
            "min_period_days": min_period,
        },
    )


def cache_is_valid(path: Path, expected_time_size: int) -> bool:
    if not path.exists():
        return False
    try:
        da = open_single_dataarray(path)
        text = str(da.attrs.get("filter", "")).lower()
        valid_method = "2-90" in text and "daily climatology" in text
        return valid_method and da.sizes.get("time") >= expected_time_size
    except Exception:
        return False


def open_single_dataarray(path: Path) -> xr.DataArray:
    ds = xr.open_dataset(path, decode_times=True)
    data_vars = list(ds.data_vars)
    if len(data_vars) != 1:
        raise ValueError(f"{path} contains multiple data variables: {data_vars}")
    return ds[data_vars[0]]


def load_or_build_bandpass(case: str, precip: xr.DataArray, args: argparse.Namespace) -> xr.DataArray:
    cache_path = args.cache_dir / f"{case}_pr_2_90.nc"
    use_cache = (
        cache_path.exists()
        and not args.force_bandpass
        and cache_is_valid(cache_path, precip.sizes["time"])
    )
    if use_cache:
        band = open_single_dataarray(cache_path)
        band = subset_region(band, args.lon_min, args.lon_max, args.lat_min, args.lat_max)
        if args.quick_days is not None:
            band = band.isel(time=slice(0, args.quick_days))
        band, precip_aligned = xr.align(band, precip, join="inner")
        band = band.sel(time=precip_aligned.time, lat=precip_aligned.lat, lon=precip_aligned.lon)
        return band.transpose("time", "lat", "lon").astype("float32").load()

    print(f"Building 2-90 day bandpass for {case}", flush=True)
    clim = daily_climatology(precip)
    seasonal = broadcast_daily_climatology(clim, precip.time)
    anomaly = precip - seasonal
    band = bandpass_fft(anomaly, args.band_min_period, args.band_max_period)
    if args.quick_days is None:
        write_dataset(cache_path, band)
    return band.load()


def infer_regular_step(coord: xr.DataArray) -> float:
    values = np.asarray(coord.values, dtype=np.float64)
    if values.size < 2:
        return 1.0
    diffs = np.abs(np.diff(values))
    diffs = diffs[np.isfinite(diffs)]
    return float(np.median(diffs)) if diffs.size else 1.0


def gridcell_area(da: xr.DataArray) -> xr.DataArray:
    lat_step_deg = infer_regular_step(da["lat"])
    lon_step_deg = infer_regular_step(da["lon"])
    lon_2d, lat_2d = np.meshgrid(
        np.asarray(da["lon"].values, dtype=np.float64),
        np.asarray(da["lat"].values, dtype=np.float64),
    )
    area_m2 = (
        np.deg2rad(lon_step_deg)
        * EARTH_RADIUS_M
        * np.cos(np.deg2rad(lat_2d))
        * np.deg2rad(lat_step_deg)
        * EARTH_RADIUS_M
    )
    return xr.DataArray(area_m2, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon}, name="area")


def weighted_mean(field: xr.DataArray, area: xr.DataArray) -> float:
    return float(field.weighted(area).mean(("lat", "lon"), skipna=True))


def quantile_label(quantile: float) -> str:
    return f"p{quantile * 100:g}".replace(".", "p")


def drop_quantile_coord(array: xr.DataArray) -> xr.DataArray:
    if "quantile" in array.coords:
        array = array.drop_vars("quantile")
    return array


def safe_ratio(p4k: xr.DataArray, cntl: xr.DataArray) -> xr.DataArray:
    return xr.where((cntl > 0) & np.isfinite(cntl) & np.isfinite(p4k), p4k / cntl, np.nan)


def percent_per_k(p4k: xr.DataArray, cntl: xr.DataArray, warming_k: float) -> xr.DataArray:
    return 100.0 * (safe_ratio(p4k, cntl) - 1.0) / warming_k


def log_ratio_per_k(p4k: xr.DataArray, cntl: xr.DataArray, warming_k: float) -> xr.DataArray:
    ratio = safe_ratio(p4k, cntl)
    return np.log(ratio.where(ratio > 0)) / warming_k


def scalar_percent_per_k(p4k: float, cntl: float, warming_k: float) -> float:
    if cntl <= 0 or not np.isfinite(cntl) or not np.isfinite(p4k):
        return np.nan
    return 100.0 * (p4k / cntl - 1.0) / warming_k


def scalar_log_ratio_per_k(p4k: float, cntl: float, warming_k: float) -> float:
    if cntl <= 0 or p4k <= 0 or not np.isfinite(cntl) or not np.isfinite(p4k):
        return np.nan
    return float(np.log(p4k / cntl) / warming_k)


def load_land_sea_mask(args: argparse.Namespace, template: xr.DataArray) -> xr.DataArray:
    if not args.mask_path.exists():
        return xr.full_like(template.isel(time=0, drop=True), np.nan, dtype=np.float32).rename("sea_land_mask")
    mask = open_single_dataarray(args.mask_path)
    mask = subset_region(mask, args.lon_min, args.lon_max, args.lat_min, args.lat_max)
    for coord in list(mask.coords):
        if coord not in mask.dims and coord not in {"lat", "lon"}:
            mask = mask.drop_vars(coord)
    if not np.array_equal(mask.lat.values, template.lat.values) or not np.array_equal(mask.lon.values, template.lon.values):
        mask = mask.interp(lat=template.lat, lon=template.lon, method="nearest")
    mask.name = "sea_land_mask"
    mask.attrs["description"] = "0=land, 1=sea"
    return mask.load()


def basin_label(lon: float, sea_land: float) -> str:
    if np.isfinite(sea_land) and sea_land < 0.5:
        return "land"
    lon = lon % 360.0
    if 30.0 <= lon < 120.0:
        return "indian_ocean"
    if 120.0 <= lon < 290.0:
        return "pacific_ocean"
    return "atlantic_ocean"


def add_change_fields(ds: xr.Dataset, base_name: str, cntl: xr.DataArray, p4k: xr.DataArray, args: argparse.Namespace) -> None:
    ds[f"cntl_{base_name}"] = cntl
    ds[f"p4k_{base_name}"] = p4k
    ds[f"p4k_minus_cntl_{base_name}"] = p4k - cntl
    ds[f"{base_name}_percent_per_k"] = percent_per_k(p4k, cntl, args.warming_k)
    ds[f"{base_name}_log_ratio_per_k"] = log_ratio_per_k(p4k, cntl, args.warming_k)


def compute_conditional_probability(
    experiment: str,
    quantile: float,
    extreme: xr.DataArray,
    active: xr.DataArray,
) -> dict[str, float | str]:
    inactive = ~active
    extreme_active = extreme & active
    extreme_inactive = extreme & inactive
    p_active = float(extreme_active.sum() / active.sum())
    p_inactive = float(extreme_inactive.sum() / inactive.sum())
    odds_active = p_active / (1.0 - p_active) if p_active < 1.0 else np.inf
    odds_inactive = p_inactive / (1.0 - p_inactive) if p_inactive < 1.0 else np.inf
    fraction_extreme_active = float(extreme_active.sum() / extreme.sum())
    return {
        "experiment": experiment,
        "extreme_label": quantile_label(quantile),
        "extreme_quantile": quantile,
        "p_extreme_given_active_2_90": p_active,
        "p_extreme_given_inactive_2_90": p_inactive,
        "risk_ratio_active_vs_inactive": p_active / p_inactive if p_inactive > 0 else np.nan,
        "odds_ratio_active_vs_inactive": odds_active / odds_inactive if odds_inactive > 0 else np.nan,
        "fraction_extremes_in_active_2_90_phase": fraction_extreme_active,
        "n_extreme_points": int(extreme.sum()),
        "n_active_points": int(active.sum()),
    }


def summarize_conditional(rows: list[dict[str, float | str]], warming_k: float) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    comparison_rows = []
    metrics = [
        "p_extreme_given_active_2_90",
        "p_extreme_given_inactive_2_90",
        "risk_ratio_active_vs_inactive",
        "odds_ratio_active_vs_inactive",
        "fraction_extremes_in_active_2_90_phase",
    ]
    for label, group in table.groupby("extreme_label", sort=False):
        indexed = group.set_index("experiment")
        for metric in metrics:
            cntl = float(indexed.loc["CNTL", metric])
            p4k = float(indexed.loc["P4K", metric])
            comparison_rows.append(
                {
                    "experiment": "P4K-CNTL",
                    "extreme_label": label,
                    "extreme_quantile": float(indexed.loc["CNTL", "extreme_quantile"]),
                    "metric": metric,
                    "cntl": cntl,
                    "p4k": p4k,
                    "difference_p4k_minus_cntl": p4k - cntl,
                    "percent_per_k": scalar_percent_per_k(p4k, cntl, warming_k),
                    "log_ratio_per_k": scalar_log_ratio_per_k(p4k, cntl, warming_k),
                }
            )
    return pd.concat([table, pd.DataFrame(comparison_rows)], ignore_index=True, sort=False)


def decomposition_for_case(precip: xr.DataArray, band: xr.DataArray, low_period: float) -> dict[str, xr.DataArray | float]:
    climatology = daily_climatology(precip)
    seasonal = broadcast_daily_climatology(climatology, precip.time)
    anomaly = precip - seasonal
    lowfreq = lowpass_fft(anomaly, low_period)
    band = band.sel(time=precip.time, lat=precip.lat, lon=precip.lon)
    residual = anomaly - lowfreq - band
    closure = seasonal + lowfreq + band + residual
    closure_error = float(np.nanmax(np.abs((closure - precip).values)))
    return {
        "seasonal": seasonal.astype("float32"),
        "lowfreq": lowfreq.astype("float32"),
        "band": band.astype("float32"),
        "residual": residual.astype("float32"),
        "closure_max_abs_mm_day": closure_error,
    }


def decomposition_stats(
    experiment: str,
    quantile: float,
    precip: xr.DataArray,
    mask: xr.DataArray,
    components: dict[str, xr.DataArray | float],
) -> dict[str, float | str]:
    rows: dict[str, float | str] = {
        "experiment": experiment,
        "extreme_label": quantile_label(quantile),
        "extreme_quantile": quantile,
        "n_extreme_points": int(mask.sum()),
        "mean_pr_extreme_mm_day": float(precip.where(mask).mean(skipna=True)),
        "closure_max_abs_mm_day": float(components["closure_max_abs_mm_day"]),
    }
    mean_pr = float(rows["mean_pr_extreme_mm_day"])
    for label in ("seasonal", "lowfreq", "band", "residual"):
        component = components[label]
        assert isinstance(component, xr.DataArray)
        mean_value = float(component.where(mask).mean(skipna=True))
        rows[f"mean_{label}_on_extreme_days_mm_day"] = mean_value
        rows[f"mean_{label}_fraction_of_mean_pr"] = mean_value / mean_pr if mean_pr != 0 else np.nan

    band = components["band"]
    assert isinstance(band, xr.DataArray)
    ratio = band / precip
    rows["mean_signed_2_90_fraction_of_pr"] = float(ratio.where(mask).mean(skipna=True))
    rows["mean_positive_2_90_fraction_of_pr"] = float((xr.where(band > 0, band, 0.0) / precip).where(mask).mean(skipna=True))
    rows["mean_abs_2_90_fraction_of_pr"] = float((np.abs(band) / precip).where(mask).mean(skipna=True))
    return rows


def build_decomposition_table(
    precip: dict[str, xr.DataArray],
    band: dict[str, xr.DataArray],
    extreme_masks: dict[tuple[str, float], xr.DataArray],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows = []
    components_by_case = {}
    for experiment in ("CNTL", "P4K"):
        components_by_case[experiment] = decomposition_for_case(precip[experiment], band[experiment], args.band_max_period)
        for quantile in args.quantiles:
            rows.append(
                decomposition_stats(
                    experiment,
                    quantile,
                    precip[experiment],
                    extreme_masks[(experiment, quantile)],
                    components_by_case[experiment],
                )
            )

    table = pd.DataFrame(rows)
    comparison_rows = []
    metrics = [
        "mean_signed_2_90_fraction_of_pr",
        "mean_positive_2_90_fraction_of_pr",
        "mean_abs_2_90_fraction_of_pr",
        "mean_band_on_extreme_days_mm_day",
        "mean_band_fraction_of_mean_pr",
    ]
    for label, group in table.groupby("extreme_label", sort=False):
        indexed = group.set_index("experiment")
        for metric in metrics:
            cntl = float(indexed.loc["CNTL", metric])
            p4k = float(indexed.loc["P4K", metric])
            comparison_rows.append(
                {
                    "experiment": "P4K-CNTL",
                    "extreme_label": label,
                    "extreme_quantile": float(indexed.loc["CNTL", "extreme_quantile"]),
                    "metric": metric,
                    "cntl": cntl,
                    "p4k": p4k,
                    "difference_p4k_minus_cntl": p4k - cntl,
                    "percent_per_k": scalar_percent_per_k(p4k, cntl, args.warming_k),
                    "log_ratio_per_k": scalar_log_ratio_per_k(p4k, cntl, args.warming_k),
                }
            )
    return pd.concat([table, pd.DataFrame(comparison_rows)], ignore_index=True, sort=False)


def make_gridpoint_table(ds: xr.Dataset, mask: xr.DataArray, quantiles: list[float]) -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "lat": np.repeat(ds.lat.values, ds.sizes["lon"]),
            "lon": np.tile(ds.lon.values, ds.sizes["lat"]),
            "sea_land_mask": np.asarray(mask.values).ravel(),
        }
    )
    base["land_ocean"] = np.where(base["sea_land_mask"] >= 0.5, "ocean", "land")
    base["basin"] = [basin_label(lon, sea_land) for lon, sea_land in zip(base["lon"], base["sea_land_mask"])]

    variables = [
        "pr_2_90_variance_percent_per_k",
        "pr_2_90_variance_log_ratio_per_k",
        "p4k_minus_cntl_pr_2_90_variance",
    ]
    for quantile in quantiles:
        label = quantile_label(quantile)
        variables.extend(
            [
                f"{label}_intensity_percent_per_k",
                f"{label}_intensity_log_ratio_per_k",
                f"{label}_frequency_percent_per_k",
                f"{label}_frequency_log_ratio_per_k",
                f"p4k_minus_cntl_{label}_intensity",
                f"p4k_minus_cntl_{label}_frequency_cntl_threshold",
            ]
        )

    for var_name in variables:
        if var_name in ds:
            base[var_name] = np.asarray(ds[var_name].values).ravel()
    return base


def build_summary(
    diagnostics: xr.Dataset,
    area: xr.DataArray,
    quantiles: list[float],
    conditional: pd.DataFrame,
    decomposition: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    metric_names = [
        "cntl_pr_2_90_variance",
        "p4k_pr_2_90_variance",
        "p4k_minus_cntl_pr_2_90_variance",
        "pr_2_90_variance_percent_per_k",
        "pr_2_90_variance_log_ratio_per_k",
    ]
    for name in metric_names:
        rows.append({"section": "map_mean", "metric": name, "value": weighted_mean(diagnostics[name], area)})

    for quantile in quantiles:
        label = quantile_label(quantile)
        for name in (
            f"{label}_intensity_percent_per_k",
            f"{label}_intensity_log_ratio_per_k",
            f"{label}_frequency_percent_per_k",
            f"{label}_frequency_log_ratio_per_k",
        ):
            rows.append({"section": "map_mean", "metric": name, "value": weighted_mean(diagnostics[name], area)})

        x = np.asarray(diagnostics["pr_2_90_variance_percent_per_k"].values).ravel()
        for y_name in (f"{label}_frequency_percent_per_k", f"{label}_intensity_percent_per_k"):
            y = np.asarray(diagnostics[y_name].values).ravel()
            valid = np.isfinite(x) & np.isfinite(y)
            corr = float(np.corrcoef(x[valid], y[valid])[0, 1]) if np.sum(valid) > 2 else np.nan
            rows.append({"section": "spatial_correlation", "metric": f"variance_vs_{y_name}", "value": corr})

    comparison = conditional[conditional["experiment"] == "P4K-CNTL"]
    for _, row in comparison.iterrows():
        rows.append(
            {
                "section": "conditional_probability",
                "metric": f"{row['extreme_label']}_{row['metric']}_difference",
                "value": row["difference_p4k_minus_cntl"],
            }
        )

    decomp_comparison = decomposition[decomposition["experiment"] == "P4K-CNTL"]
    for _, row in decomp_comparison.iterrows():
        rows.append(
            {
                "section": "extreme_day_decomposition",
                "metric": f"{row['extreme_label']}_{row['metric']}_difference",
                "value": row["difference_p4k_minus_cntl"],
            }
        )
    return pd.DataFrame(rows)


def plot_maps(diagnostics: xr.Dataset, quantiles: list[float], output_path: Path) -> None:
    panels = [("pr_2_90_variance_percent_per_k", "2-90d variance", "% K$^{-1}$")]
    for quantile in quantiles:
        label = quantile_label(quantile)
        panels.append((f"{label}_intensity_percent_per_k", f"{label.upper()} intensity", "% K$^{-1}$"))
        panels.append((f"{label}_frequency_percent_per_k", f"{label.upper()} frequency", "% K$^{-1}$"))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 3.5), squeeze=False)
    for ax, (var_name, title, cbar_label) in zip(axes.ravel(), panels):
        data = diagnostics[var_name]
        finite = np.asarray(data.values[np.isfinite(data.values)])
        vmax = float(np.nanpercentile(np.abs(finite), 98)) if finite.size else 1.0
        vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
        mesh = ax.pcolormesh(data.lon, data.lat, data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax.set_title(title)
        ax.set_xlabel("Lon")
        ax.set_ylabel("Lat")
        ax.grid(alpha=0.2)
        fig.colorbar(mesh, ax=ax, shrink=0.8, label=cbar_label)
    fig.suptitle("P4K-CNTL intraseasonal variability and extreme precipitation changes")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def plot_scatter(grid: pd.DataFrame, quantiles: list[float], output_path: Path) -> None:
    n_rows = len(quantiles)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10.5, 4.2 * n_rows), squeeze=False)
    colors = {"land": "#8c6d31", "ocean": "#1f78b4"}
    x_name = "pr_2_90_variance_percent_per_k"
    for row, quantile in enumerate(quantiles):
        label = quantile_label(quantile)
        for col, y_name in enumerate((f"{label}_frequency_percent_per_k", f"{label}_intensity_percent_per_k")):
            ax = axes[row, col]
            for land_ocean, group in grid.groupby("land_ocean"):
                ax.scatter(
                    group[x_name],
                    group[y_name],
                    s=10,
                    alpha=0.42,
                    label=land_ocean,
                    color=colors.get(land_ocean, "0.5"),
                    edgecolor="none",
                )
            valid = np.isfinite(grid[x_name]) & np.isfinite(grid[y_name])
            corr = float(np.corrcoef(grid.loc[valid, x_name], grid.loc[valid, y_name])[0, 1]) if valid.sum() > 2 else np.nan
            ax.axhline(0, color="0.3", lw=0.8)
            ax.axvline(0, color="0.3", lw=0.8)
            ax.set_xlabel("2-90d variance change (% K$^{-1}$)")
            ax.set_ylabel(f"{label.upper()} {'frequency' if col == 0 else 'intensity'} change (% K$^{{-1}}$)")
            ax.set_title(f"{label.upper()} r={corr:.2f}")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
    fig.suptitle("Spatial relationship between 2-90d variance and extremes")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def plot_decomposition(decomposition: pd.DataFrame, output_path: Path) -> None:
    experiments = ["CNTL", "P4K"]
    quantiles = list(decomposition.loc[decomposition["experiment"].isin(experiments), "extreme_label"].unique())
    components = ["seasonal", "lowfreq", "band", "residual"]
    colors = {"seasonal": "#4daf4a", "lowfreq": "#984ea3", "band": "#ff7f00", "residual": "#377eb8"}

    fig, axes = plt.subplots(1, len(quantiles), figsize=(5.0 * len(quantiles), 4.2), squeeze=False)
    for ax, label in zip(axes.ravel(), quantiles):
        subset = decomposition[(decomposition["experiment"].isin(experiments)) & (decomposition["extreme_label"] == label)]
        x = np.arange(len(experiments))
        bottom_pos = np.zeros(len(experiments))
        bottom_neg = np.zeros(len(experiments))
        indexed = subset.set_index("experiment")
        for component in components:
            values = np.array([indexed.loc[exp, f"mean_{component}_on_extreme_days_mm_day"] for exp in experiments], dtype=float)
            bottoms = np.where(values >= 0, bottom_pos, bottom_neg)
            ax.bar(x, values, bottom=bottoms, label=component, color=colors[component])
            bottom_pos = np.where(values >= 0, bottom_pos + values, bottom_pos)
            bottom_neg = np.where(values < 0, bottom_neg + values, bottom_neg)
        ax.set_xticks(x)
        ax.set_xticklabels(experiments)
        ax.set_title(label.upper())
        ax.set_ylabel("Mean component on extreme days (mm day$^{-1}$)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Extreme-day precipitation decomposition")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def plot_conditional_probability(conditional: pd.DataFrame, output_path: Path) -> None:
    rows = conditional[conditional["experiment"].isin(["CNTL", "P4K"])].copy()
    labels = list(rows["extreme_label"].unique())
    x = np.arange(len(labels))
    width = 0.35
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    metrics = [
        ("p_extreme_given_active_2_90", "P(extreme | active)"),
        ("p_extreme_given_inactive_2_90", "P(extreme | inactive)"),
        ("risk_ratio_active_vs_inactive", "Risk ratio"),
    ]
    indexed = rows.set_index(["experiment", "extreme_label"])
    for ax, (metric, title) in zip(axes, metrics):
        for offset, experiment in [(-width / 2, "CNTL"), (width / 2, "P4K")]:
            values = [indexed.loc[(experiment, label), metric] for label in labels]
            ax.bar(x + offset, values, width=width, label=experiment, color=colors[experiment])
        ax.set_xticks(x)
        ax.set_xticklabels([label.upper() for label in labels])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Extreme precipitation conditioned on active 2-90d wet phase")
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    precip: dict[str, xr.DataArray] = {}
    band: dict[str, xr.DataArray] = {}
    scales: dict[str, float] = {}
    for experiment, path in {"CNTL": args.cntl_pr, "P4K": args.p4k_pr}.items():
        case = experiment.lower()
        precip[experiment], scales[experiment] = open_precip_mm_day(path, case, args)
        band[experiment] = load_or_build_bandpass(case, precip[experiment], args)

    precip["CNTL"], precip["P4K"], band["CNTL"], band["P4K"] = xr.align(
        precip["CNTL"], precip["P4K"], band["CNTL"], band["P4K"], join="inner"
    )

    area = gridcell_area(precip["CNTL"])
    sea_land_mask = load_land_sea_mask(args, precip["CNTL"])
    diagnostics = xr.Dataset({"sea_land_mask": sea_land_mask})

    cntl_variance = band["CNTL"].var("time", skipna=True)
    p4k_variance = band["P4K"].var("time", skipna=True)
    add_change_fields(diagnostics, "pr_2_90_variance", cntl_variance, p4k_variance, args)

    active_threshold = args.active_threshold_factor * float(band["CNTL"].std(skipna=True))
    active_masks = {
        "CNTL": band["CNTL"] >= active_threshold,
        "P4K": band["P4K"] >= active_threshold,
    }

    thresholds: dict[float, xr.DataArray] = {}
    extreme_masks: dict[tuple[str, float], xr.DataArray] = {}
    conditional_rows: list[dict[str, float | str]] = []
    for quantile in args.quantiles:
        label = quantile_label(quantile)
        cntl_threshold = drop_quantile_coord(precip["CNTL"].quantile(quantile, dim="time"))
        p4k_threshold = drop_quantile_coord(precip["P4K"].quantile(quantile, dim="time"))
        thresholds[quantile] = cntl_threshold
        add_change_fields(diagnostics, f"{label}_intensity", cntl_threshold, p4k_threshold, args)

        for experiment in ("CNTL", "P4K"):
            extreme_masks[(experiment, quantile)] = precip[experiment] >= cntl_threshold
            conditional_rows.append(
                compute_conditional_probability(
                    experiment,
                    quantile,
                    extreme_masks[(experiment, quantile)],
                    active_masks[experiment],
                )
            )

        cntl_freq = extreme_masks[("CNTL", quantile)].mean("time")
        p4k_freq = extreme_masks[("P4K", quantile)].mean("time")
        add_change_fields(diagnostics, f"{label}_frequency_cntl_threshold", cntl_freq, p4k_freq, args)
        diagnostics = diagnostics.rename(
            {
                f"{label}_frequency_cntl_threshold_percent_per_k": f"{label}_frequency_percent_per_k",
                f"{label}_frequency_cntl_threshold_log_ratio_per_k": f"{label}_frequency_log_ratio_per_k",
            }
        )

    conditional = summarize_conditional(conditional_rows, args.warming_k)
    decomposition = build_decomposition_table(precip, band, extreme_masks, args)

    diagnostics.attrs.update(
        {
            "pr_scale_cntl": scales["CNTL"],
            "pr_scale_p4k": scales["P4K"],
            "warming_k": args.warming_k,
            "bandpass_method": "daily climatology removed before FFT 2-90 day bandpass",
            "extreme_threshold_reference": "CNTL local precipitation quantile",
            "active_2_90_phase": f"pr_2_90 >= {args.active_threshold_factor:g} x CNTL std",
            "active_2_90_threshold_mm_day": active_threshold,
        }
    )

    grid = make_gridpoint_table(diagnostics, sea_land_mask, args.quantiles)
    summary = build_summary(diagnostics, area, args.quantiles, conditional, decomposition)

    write_dataset(args.output_dir / "diagnostics.nc", diagnostics)
    write_table(args.output_dir / "gridpoint_metrics.csv", grid)
    write_table(args.output_dir / "conditional_probability.csv", conditional)
    write_table(args.output_dir / "extreme_day_decomposition.csv", decomposition)
    write_table(args.output_dir / "summary.csv", summary)

    plot_maps(diagnostics, args.quantiles, args.output_dir / "maps_intraseasonal_extreme_changes.png")
    plot_scatter(grid, args.quantiles, args.output_dir / "scatter_variance_vs_extreme_change.png")
    plot_decomposition(decomposition, args.output_dir / "extreme_day_decomposition.png")
    plot_conditional_probability(conditional, args.output_dir / "conditional_probability_active_phase.png")

    print(f"Wrote diagnostics: {args.output_dir / 'diagnostics.nc'}")
    print(f"Wrote summary: {args.output_dir / 'summary.csv'}")
    print(f"Wrote gridpoint metrics: {args.output_dir / 'gridpoint_metrics.csv'}")
    print(f"Wrote conditional probability: {args.output_dir / 'conditional_probability.csv'}")
    print(f"Wrote extreme-day decomposition: {args.output_dir / 'extreme_day_decomposition.csv'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
