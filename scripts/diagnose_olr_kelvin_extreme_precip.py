#!/usr/bin/env python3
"""Diagnose OLR-Kelvin associated extreme precipitation events.

This script keeps the event definition independent:

* precipitation defines local extreme events;
* OLR defines convective Kelvin wave activity;
* dynamical fields are used only as supporting diagnostics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


BASE_DIR = Path("/work/mh1498/m301257")
CODE_DIR = BASE_DIR / "code_extreme_event"
DATA_DIR = CODE_DIR / "data"
PROCESSED_DIR = BASE_DIR / "Kelvin_wave_response_warming_2026" / "processed_data_lat_30"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from wave_tools.filters import CCKWFilter  # noqa: E402


DYNAMIC_FIELDS = {
    "ua850": (DATA_DIR / "wind_850hpa_lat30" / "{var}_850hpa_{case}_lat30.nc", "ua"),
    "va850": (DATA_DIR / "wind_850hpa_lat30" / "{var}_850hpa_{case}_lat30.nc", "va"),
    "wa850": (DATA_DIR / "omega_850hpa_lat30" / "{var}_850hpa_{case}_lat30.nc", "wa"),
    "hus850": (DATA_DIR / "hus_850hpa_lat30" / "{var}_850hpa_{case}_lat30.nc", "hus"),
    "ta850": (DATA_DIR / "temp_850hpa_lat30" / "{var}_850hpa_{case}_lat30.nc", "ta"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use OLR-filtered Kelvin wave activity to diagnose independently "
            "associated extreme precipitation events."
        )
    )
    parser.add_argument("--case", choices=("cntl", "p4k"), default="cntl")
    parser.add_argument("--pr-path", type=Path, default=None)
    parser.add_argument("--olr-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=CODE_DIR / "outputs" / "olr_kelvin_extreme_precip")
    parser.add_argument("--extreme-quantile", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--response-lat-min", type=float, default=-30.0)
    parser.add_argument("--response-lat-max", type=float, default=30.0)
    parser.add_argument("--filter-lat-min", type=float, default=-15.0)
    parser.add_argument("--filter-lat-max", type=float, default=15.0)
    parser.add_argument("--index-lat-min", type=float, default=-10.0)
    parser.add_argument("--index-lat-max", type=float, default=10.0)
    parser.add_argument("--lag-min", type=int, default=-5)
    parser.add_argument("--lag-max", type=int, default=5)
    parser.add_argument("--pr-scale", type=float, default=86400.0, help="Scale precipitation to mm/day.")
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--n-harm", type=int, default=3)
    parser.add_argument("--force-filter", action="store_true")
    parser.add_argument("--skip-dynamics", action="store_true")
    return parser.parse_args()


def default_pr_path(case: str) -> Path:
    return PROCESSED_DIR / "2d_layers" / f"pr_{case}" / "pr_2deg_interp.nc"


def default_olr_path(case: str) -> Path:
    return PROCESSED_DIR / "2d_layers" / f"rlut_{case}" / "rlut_2deg_interp.nc"


def open_dataarray(path: Path, var_name: str | None = None) -> xr.DataArray:
    ds = xr.open_dataset(path)
    if var_name is None:
        data_vars = list(ds.data_vars)
        if len(data_vars) != 1:
            raise ValueError(f"{path} has multiple data variables: {data_vars}; pass var_name.")
        var_name = data_vars[0]
    return ds[var_name]


def drop_quantile_coord(array: xr.DataArray) -> xr.DataArray:
    if "quantile" in array.coords:
        array = array.drop_vars("quantile")
    return array


def align_field_to_precip(field: xr.DataArray, precip: xr.DataArray) -> xr.DataArray:
    field = field.sortby("lat").sel(lat=slice(float(precip.lat.min()), float(precip.lat.max())))
    if not np.array_equal(field.lat.values, precip.lat.values) or not np.array_equal(field.lon.values, precip.lon.values):
        field = field.interp(lat=precip.lat, lon=precip.lon)
    field, _ = xr.align(field, precip, join="inner")
    return field.transpose("time", "lat", "lon")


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


def run_or_load_olr_kelvin(olr: xr.DataArray, args: argparse.Namespace) -> xr.DataArray:
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (
        f"olr_kelvin_{args.case}_filter_lat_{args.filter_lat_min:g}_{args.filter_lat_max:g}.nc"
    )

    if cache_path.exists() and not args.force_filter:
        return open_dataarray(cache_path)

    olr_for_filter = fill_missing_for_filtering(olr)
    wave_filter = CCKWFilter(
        ds=olr_for_filter,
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
    kelvin.attrs["active_phase"] = "negative OLR Kelvin anomaly; -olr_kelvin >= sigma threshold"
    kelvin.to_netcdf(cache_path)
    return kelvin


def safe_divide(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    return xr.where(denominator > 0, numerator / denominator, np.nan)


def scalar_event_metrics(mask_extreme: xr.DataArray, active_tlon: xr.DataArray) -> dict[str, float]:
    active_3d = active_tlon.broadcast_like(mask_extreme)
    associated = mask_extreme & active_3d
    inactive_3d = ~active_3d
    inactive_extreme = mask_extreme & inactive_3d

    fraction = associated.sum() / mask_extreme.sum()
    p_active = associated.sum() / active_3d.sum()
    p_inactive = inactive_extreme.sum() / inactive_3d.sum()
    risk_ratio = p_active / p_inactive

    return {
        "fraction_extreme_with_olr_kelvin": float(fraction),
        "p_extreme_given_olr_kelvin": float(p_active),
        "p_extreme_given_no_olr_kelvin": float(p_inactive),
        "risk_ratio": float(risk_ratio),
        "n_extreme_gridpoints": int(mask_extreme.sum()),
        "n_kelvin_extreme_gridpoints": int(associated.sum()),
    }


def lagged_metrics(mask_extreme: xr.DataArray, active_tlon: xr.DataArray, lag_min: int, lag_max: int) -> pd.DataFrame:
    rows = []
    for lag in range(lag_min, lag_max + 1):
        # Positive lag means OLR-Kelvin activity leads precipitation by lag days.
        shifted_active = active_tlon.shift(time=lag, fill_value=False)
        row = {"lag_days_kelvin_leads_pr": lag}
        row.update(scalar_event_metrics(mask_extreme, shifted_active))
        rows.append(row)
    return pd.DataFrame(rows)


def spatial_metrics(mask_extreme: xr.DataArray, active_tlon: xr.DataArray) -> xr.Dataset:
    active_3d = active_tlon.broadcast_like(mask_extreme)
    inactive_3d = ~active_3d
    associated = mask_extreme & active_3d
    inactive_extreme = mask_extreme & inactive_3d

    fraction_xy = safe_divide(associated.sum("time"), mask_extreme.sum("time"))
    p_active_xy = safe_divide(associated.sum("time"), active_3d.sum("time"))
    p_inactive_xy = safe_divide(inactive_extreme.sum("time"), inactive_3d.sum("time"))
    risk_ratio_xy = p_active_xy / p_inactive_xy

    return xr.Dataset(
        {
            "fraction_extreme_with_olr_kelvin_xy": fraction_xy,
            "p_extreme_given_olr_kelvin_xy": p_active_xy,
            "p_extreme_given_no_olr_kelvin_xy": p_inactive_xy,
            "risk_ratio_xy": risk_ratio_xy,
            "extreme_count_xy": mask_extreme.sum("time"),
            "kelvin_extreme_count_xy": associated.sum("time"),
        }
    )


def daily_anomaly(field: xr.DataArray) -> xr.DataArray:
    climatology = field.groupby("time.dayofyear").mean("time")
    return field.groupby("time.dayofyear") - climatology


def dynamic_composites(
    args: argparse.Namespace,
    precip: xr.DataArray,
    mask_extreme: xr.DataArray,
    active_tlon: xr.DataArray,
) -> xr.Dataset:
    active_3d = active_tlon.broadcast_like(mask_extreme)
    associated = mask_extreme & active_3d
    non_kelvin_extreme = mask_extreme & (~active_3d)
    outputs: dict[str, xr.DataArray] = {}

    for label, (template, var_name) in DYNAMIC_FIELDS.items():
        path = Path(str(template).format(var=var_name, case=args.case))
        if not path.exists():
            print(f"Skipping missing dynamic field: {path}")
            continue

        field = open_dataarray(path, var_name)
        field = align_field_to_precip(field, precip)
        anomaly = daily_anomaly(field)

        kelvin_mean = anomaly.where(associated).mean("time")
        all_extreme_mean = anomaly.where(mask_extreme).mean("time")
        non_kelvin_mean = anomaly.where(non_kelvin_extreme).mean("time")

        outputs[f"{label}_anom_kelvin_extreme_mean"] = kelvin_mean
        outputs[f"{label}_anom_all_extreme_mean"] = all_extreme_mean
        outputs[f"{label}_anom_non_kelvin_extreme_mean"] = non_kelvin_mean
        outputs[f"{label}_anom_kelvin_minus_non_kelvin_extreme"] = kelvin_mean - non_kelvin_mean

    return xr.Dataset(outputs)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pr_path = args.pr_path or default_pr_path(args.case)
    olr_path = args.olr_path or default_olr_path(args.case)

    precip = open_dataarray(pr_path, "pr") * args.pr_scale
    precip.name = "pr"
    precip.attrs["units"] = "mm day-1"
    precip = precip.sortby("lat").sel(lat=slice(args.response_lat_min, args.response_lat_max))
    precip = precip.transpose("time", "lat", "lon")
    precip = precip.where(precip >= 0)

    olr = open_dataarray(olr_path, "rlut")
    olr = align_field_to_precip(olr, precip)
    precip, olr = xr.align(precip, olr, join="inner")

    olr_kelvin = run_or_load_olr_kelvin(olr, args)
    olr_kelvin = olr_kelvin.sel(time=precip.time)
    if not np.array_equal(olr_kelvin.lon.values, precip.lon.values):
        olr_kelvin = olr_kelvin.interp(lon=precip.lon)

    convective_proxy = -olr_kelvin.sel(lat=slice(args.index_lat_min, args.index_lat_max)).mean("lat")
    convective_proxy.name = "olr_kelvin_convective_proxy"
    convective_sigma = convective_proxy.std()
    active_tlon = convective_proxy >= (args.sigma * convective_sigma)
    active_tlon.name = "mask_olr_kelvin_active_tlon"

    pr_threshold = drop_quantile_coord(precip.quantile(args.extreme_quantile, dim="time"))
    pr_threshold.name = f"pr_p{int(args.extreme_quantile * 100):02d}_threshold"
    mask_extreme = precip >= pr_threshold
    mask_extreme.name = "mask_pr_extreme"

    active_3d = active_tlon.broadcast_like(mask_extreme)
    associated = mask_extreme & active_3d
    associated.name = "mask_olr_kelvin_associated_extreme"

    summary = scalar_event_metrics(mask_extreme, active_tlon)
    summary.update(
        {
            "case": args.case,
            "extreme_quantile": args.extreme_quantile,
            "sigma": args.sigma,
            "response_lat_min": args.response_lat_min,
            "response_lat_max": args.response_lat_max,
            "filter_lat_min": args.filter_lat_min,
            "filter_lat_max": args.filter_lat_max,
            "index_lat_min": args.index_lat_min,
            "index_lat_max": args.index_lat_max,
            "pr_path": str(pr_path),
            "olr_path": str(olr_path),
        }
    )

    spatial = spatial_metrics(mask_extreme, active_tlon)
    lag_table = lagged_metrics(mask_extreme, active_tlon, args.lag_min, args.lag_max)

    output_ds = xr.Dataset(
        {
            pr_threshold.name: pr_threshold,
            "olr_kelvin_convective_proxy": convective_proxy,
            "mask_olr_kelvin_active_tlon": active_tlon.astype("int8"),
            "mask_pr_extreme": mask_extreme.astype("int8"),
            "mask_olr_kelvin_associated_extreme": associated.astype("int8"),
        }
    )
    output_ds = xr.merge([output_ds, spatial])
    output_ds.attrs.update({key: value for key, value in summary.items() if isinstance(value, (str, int, float))})

    qlabel = f"p{int(args.extreme_quantile * 100):02d}"
    base_name = f"{args.case}_olr_kelvin_{qlabel}_sigma{args.sigma:g}"
    output_nc = args.output_dir / f"{base_name}_diagnostics.nc"
    summary_csv = args.output_dir / f"{base_name}_summary.csv"
    lag_csv = args.output_dir / f"{base_name}_lag_metrics.csv"

    output_ds.to_netcdf(output_nc)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    lag_table.to_csv(lag_csv, index=False)

    if not args.skip_dynamics:
        dyn_ds = dynamic_composites(args, precip, mask_extreme, active_tlon)
        if dyn_ds.data_vars:
            dyn_path = args.output_dir / f"{base_name}_dynamic_composites.nc"
            dyn_ds.to_netcdf(dyn_path)
            print(f"Wrote dynamic composites: {dyn_path}")

    print(f"Wrote diagnostics: {output_nc}")
    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote lag metrics: {lag_csv}")
    print(pd.Series(summary))


if __name__ == "__main__":
    main()
