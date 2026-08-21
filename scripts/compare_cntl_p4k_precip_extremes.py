#!/usr/bin/env python3
"""Compare CNTL and P4K precipitation PDFs, extremes, and frequency changes."""

from __future__ import annotations

import argparse
import os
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
SECONDS_PER_DAY = 86400.0
EARTH_RADIUS_M = 6.371e6

DEFAULT_BIN_EDGES = (
    0.0,
    0.1,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    40.0,
    50.0,
    75.0,
    100.0,
    125.0,
    150.0,
    200.0,
    250.0,
    300.0,
    400.0,
    500.0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build clean CNTL/P4K precipitation diagnostics: area-weighted PDF, "
            "local extreme intensity, and P4K frequency change relative to CNTL thresholds."
        )
    )
    parser.add_argument(
        "--cntl-pr",
        type=Path,
        default=DATA_ROOT / "2d_layers" / "pr_cntl" / "pr_2deg_interp.nc",
        help="CNTL precipitation NetCDF.",
    )
    parser.add_argument(
        "--p4k-pr",
        type=Path,
        default=DATA_ROOT / "2d_layers" / "pr_p4k" / "pr_2deg_interp.nc",
        help="P4K precipitation NetCDF.",
    )
    parser.add_argument("--var-name", default="pr")
    parser.add_argument("--output-dir", type=Path, default=CODE_DIR / "figures" / "precip_extreme_statistics")
    parser.add_argument("--region-name", default="tropics_30S30N")
    parser.add_argument("--lon-min", type=float, default=0.0)
    parser.add_argument("--lon-max", type=float, default=360.0)
    parser.add_argument("--lat-min", type=float, default=-30.0)
    parser.add_argument("--lat-max", type=float, default=30.0)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.95, 0.99])
    parser.add_argument(
        "--extreme-pdf-quantiles",
        type=float,
        nargs="+",
        default=[0.95, 0.99],
        help=(
            "Area-time quantiles used to condition the extreme precipitation PDF. "
            "Each experiment is normalized over samples above its own high-rainfall threshold."
        ),
    )
    parser.add_argument("--tail-thresholds", type=float, nargs="+", default=[20.0, 50.0, 100.0])
    parser.add_argument("--bin-edges", type=float, nargs="+", default=list(DEFAULT_BIN_EDGES))
    parser.add_argument(
        "--pr-scale",
        type=float,
        default=None,
        help="Optional fixed scale to convert input precipitation to mm/day. "
        "If omitted, units and a small sample mean are used.",
    )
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
    sample_value = float(sample.load())
    return SECONDS_PER_DAY if sample_value < 0.1 else 1.0


def open_precip_mm_day(path: Path, args: argparse.Namespace) -> tuple[xr.DataArray, float]:
    if not path.exists():
        raise FileNotFoundError(path)

    with xr.open_dataset(path, decode_times=True) as ds:
        da = ds[args.var_name]
        da = subset_region(da, args.lon_min, args.lon_max, args.lat_min, args.lat_max)
        if args.start_date is not None or args.end_date is not None:
            da = da.sel(time=slice(args.start_date, args.end_date))
        scale = choose_pr_scale(da, args.pr_scale)
        da = (da * scale).transpose("time", "lat", "lon")
        da = da.where(da >= 0.0)
        da.name = args.var_name
        da.attrs["units"] = "mm day-1"
        da = da.load()

    return da, scale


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
    return xr.DataArray(area_m2, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})


def area_mean(field: xr.DataArray, area: xr.DataArray) -> float:
    return float(field.weighted(area).mean(("lat", "lon"), skipna=True))


def flatten_precip_and_area(precip: xr.DataArray, area: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    precip_values = np.asarray(precip.values, dtype=np.float64)
    area_values = np.broadcast_to(np.asarray(area.values, dtype=np.float64), precip_values.shape)
    valid = np.isfinite(precip_values)
    return np.clip(precip_values[valid], 0.0, None), area_values[valid]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    quantiles_array = np.asarray(quantiles, dtype=np.float64)

    sorter = np.argsort(values)
    values = values[sorter]
    weights = weights[sorter]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative = cumulative / np.sum(weights)
    return np.interp(quantiles_array, cumulative, values)


def threshold_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def compute_distribution(
    experiment: str,
    precip: xr.DataArray,
    area: xr.DataArray,
    bin_edges: np.ndarray,
    tail_thresholds: list[float],
) -> tuple[pd.DataFrame, dict[str, float]]:
    bin_left = bin_edges[:-1]
    bin_right = bin_edges[1:]
    bin_width = bin_right - bin_left
    bin_center = 0.5 * (bin_left + bin_right)

    precip_flat, area_flat = flatten_precip_and_area(precip, area)
    total_sample_area = float(area_flat.sum())
    area_by_bin, _ = np.histogram(precip_flat, bins=bin_edges, weights=area_flat)
    precip_area_by_bin, _ = np.histogram(precip_flat, bins=bin_edges, weights=precip_flat * area_flat)

    bin_area_fraction = area_by_bin / total_sample_area
    pdf_density = bin_area_fraction / bin_width
    bin_mean_contribution = precip_area_by_bin / total_sample_area
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_conditional_mean = precip_area_by_bin / area_by_bin

    p95, p99, p999 = weighted_quantile(precip_flat, area_flat, [0.95, 0.99, 0.999])
    diagnostics: dict[str, float] = {
        "sample_count": float(precip_flat.size),
        "time_size": float(precip.sizes["time"]),
        "lat_size": float(precip.sizes["lat"]),
        "lon_size": float(precip.sizes["lon"]),
        "pdf_integral": float(np.sum(pdf_density * bin_width)),
        "mean_precip_mm_day": float(np.sum(precip_flat * area_flat) / total_sample_area),
        "p95_area_time_mm_day": float(p95),
        "p99_area_time_mm_day": float(p99),
        "p999_area_time_mm_day": float(p999),
        "max_precip_mm_day": float(np.max(precip_flat)),
        "overflow_area_fraction": float(area_flat[precip_flat >= bin_edges[-1]].sum() / total_sample_area),
    }
    for threshold in tail_thresholds:
        label = threshold_label(threshold)
        mask = precip_flat >= threshold
        diagnostics[f"area_time_fraction_ge_{label}_mm_day"] = float(area_flat[mask].sum() / total_sample_area)
        diagnostics[f"mean_contribution_ge_{label}_mm_day"] = float(
            (precip_flat[mask] * area_flat[mask]).sum() / total_sample_area
        )

    distribution = pd.DataFrame(
        {
            "experiment": experiment,
            "bin_left_mm_day": bin_left,
            "bin_right_mm_day": bin_right,
            "bin_center_mm_day": bin_center,
            "bin_width_mm_day": bin_width,
            "bin_area_fraction": bin_area_fraction,
            "pdf_density": pdf_density,
            "bin_conditional_mean_mm_day": bin_conditional_mean,
            "bin_mean_contribution_mm_day": bin_mean_contribution,
        }
    )
    return distribution, diagnostics


def compute_extreme_distribution(
    experiment: str,
    precip: xr.DataArray,
    area: xr.DataArray,
    bin_edges: np.ndarray,
    extreme_quantiles: list[float],
) -> pd.DataFrame:
    bin_left = bin_edges[:-1]
    bin_right = bin_edges[1:]
    bin_width = bin_right - bin_left
    bin_center = 0.5 * (bin_left + bin_right)

    precip_flat, area_flat = flatten_precip_and_area(precip, area)
    thresholds = weighted_quantile(precip_flat, area_flat, extreme_quantiles)
    rows = []
    total_sample_area = float(area_flat.sum())
    for quantile, threshold in zip(extreme_quantiles, thresholds):
        mask = precip_flat >= threshold
        extreme_area = float(area_flat[mask].sum())
        area_by_bin, _ = np.histogram(precip_flat[mask], bins=bin_edges, weights=area_flat[mask])
        precip_area_by_bin, _ = np.histogram(
            precip_flat[mask],
            bins=bin_edges,
            weights=precip_flat[mask] * area_flat[mask],
        )

        if extreme_area > 0.0:
            extreme_area_fraction = area_by_bin / extreme_area
            extreme_pdf_density = extreme_area_fraction / bin_width
            extreme_mean_contribution = precip_area_by_bin / extreme_area
        else:
            extreme_area_fraction = np.full_like(bin_center, np.nan, dtype=np.float64)
            extreme_pdf_density = np.full_like(bin_center, np.nan, dtype=np.float64)
            extreme_mean_contribution = np.full_like(bin_center, np.nan, dtype=np.float64)

        with np.errstate(invalid="ignore", divide="ignore"):
            bin_conditional_mean = precip_area_by_bin / area_by_bin

        qlabel = f"p{int(round(quantile * 100)):02d}"
        rows.append(
            pd.DataFrame(
                {
                    "experiment": experiment,
                    "quantile": quantile,
                    "quantile_label": qlabel,
                    "threshold_mm_day": threshold,
                    "extreme_sample_area_fraction": extreme_area / total_sample_area if total_sample_area > 0.0 else np.nan,
                    "bin_left_mm_day": bin_left,
                    "bin_right_mm_day": bin_right,
                    "bin_center_mm_day": bin_center,
                    "bin_width_mm_day": bin_width,
                    "extreme_area_fraction": extreme_area_fraction,
                    "extreme_pdf_density": extreme_pdf_density,
                    "bin_conditional_mean_mm_day": bin_conditional_mean,
                    "bin_mean_contribution_mm_day": extreme_mean_contribution,
                    "pdf_integral": np.nansum(extreme_pdf_density * bin_width),
                }
            )
        )

    return pd.concat(rows, ignore_index=True)


def local_quantile(precip: xr.DataArray, quantile: float) -> xr.DataArray:
    out = precip.quantile(quantile, dim="time", skipna=True)
    if "quantile" in out.coords:
        out = out.drop_vars("quantile")
    out.name = f"pr_p{int(round(quantile * 100)):02d}"
    out.attrs["units"] = "mm day-1"
    return out


def frequency_ge_threshold(precip: xr.DataArray, threshold: xr.DataArray) -> xr.DataArray:
    valid_count = precip.count("time")
    return xr.where(valid_count > 0, (precip >= threshold).sum("time") / valid_count, np.nan)


def relative_change(p4k: xr.DataArray, cntl: xr.DataArray) -> xr.DataArray:
    return xr.where(cntl > 0, (p4k - cntl) / cntl, np.nan)


def add_summary_row(
    rows: list[dict[str, object]],
    metric: str,
    cntl: float,
    p4k: float,
    units: str,
    description: str,
) -> None:
    difference = p4k - cntl
    rel = np.nan if cntl == 0 or not np.isfinite(cntl) else 100.0 * difference / cntl
    rows.append(
        {
            "metric": metric,
            "cntl": cntl,
            "p4k": p4k,
            "difference_p4k_minus_cntl": difference,
            "relative_change_pct": rel,
            "units": units,
            "description": description,
        }
    )


def plot_pdf(distribution: pd.DataFrame, summary: pd.DataFrame, output_path: Path) -> None:
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for experiment, sub in distribution.groupby("experiment"):
        positive = sub["bin_center_mm_day"] > 0
        ax.plot(
            sub.loc[positive, "bin_center_mm_day"],
            sub.loc[positive, "pdf_density"],
            marker="o",
            ms=3,
            lw=1.6,
            color=colors.get(experiment, None),
            label=experiment,
        )

    for experiment, color in colors.items():
        p99_rows = summary[(summary["metric"] == "local_p99_threshold_area_mean")][experiment.lower()]
        if not p99_rows.empty:
            ax.axvline(float(p99_rows.iloc[0]), color=color, ls="--", lw=1.0, alpha=0.8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Daily precipitation (mm day$^{-1}$)")
    ax.set_ylabel("Area-time PDF density")
    ax.set_title("CNTL vs P4K precipitation distribution")
    ax.grid(True, which="both", lw=0.35, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_extreme_pdf(extreme_distribution: pd.DataFrame, output_path: Path) -> None:
    colors = {"CNTL": "#0072B2", "P4K": "#D55E00"}
    quantile_labels = list(dict.fromkeys(extreme_distribution["quantile_label"]))
    fig, axes = plt.subplots(
        1,
        len(quantile_labels),
        figsize=(6.2 * len(quantile_labels), 4.6),
        squeeze=False,
        sharey=True,
    )

    for ax, qlabel in zip(axes.ravel(), quantile_labels):
        qsub = extreme_distribution[extreme_distribution["quantile_label"].eq(qlabel)]
        for experiment, sub in qsub.groupby("experiment"):
            positive = (sub["bin_center_mm_day"] > 0.0) & (sub["extreme_pdf_density"] > 0.0)
            ax.plot(
                sub.loc[positive, "bin_center_mm_day"],
                sub.loc[positive, "extreme_pdf_density"],
                marker="o",
                ms=3,
                lw=1.6,
                color=colors.get(experiment, None),
                label=experiment,
            )
            threshold = float(sub["threshold_mm_day"].iloc[0])
            ax.axvline(
                threshold,
                color=colors.get(experiment, None),
                ls="--",
                lw=1.0,
                alpha=0.8,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Daily precipitation (mm day$^{-1}$)")
        ax.set_title(f"Conditional PDF >= own area-time {qlabel.upper()}")
        ax.grid(True, which="both", lw=0.35, alpha=0.35)

    axes.ravel()[0].set_ylabel("Extreme-sample PDF density")
    axes.ravel()[-1].legend(frameon=False)
    fig.suptitle("CNTL vs P4K extreme precipitation distribution", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_frequency_maps(fields: xr.Dataset, output_path: Path) -> None:
    qvars = [name for name in fields.data_vars if name.startswith("freq_relative_change_p") and name.endswith("_pct")]
    qvars = sorted(qvars)
    if not qvars:
        return

    values = []
    for name in qvars:
        arr = np.asarray(fields[name].values, dtype=np.float64)
        values.append(arr[np.isfinite(arr)])
    finite = np.concatenate(values) if values else np.array([])
    limit = 100.0
    if finite.size:
        limit = float(np.nanpercentile(np.abs(finite), 98))
        limit = max(50.0, min(300.0, limit))

    fig, axes = plt.subplots(1, len(qvars), figsize=(6.2 * len(qvars), 4.0), squeeze=False)
    for ax, name in zip(axes.ravel(), qvars):
        mesh = ax.pcolormesh(fields.lon, fields.lat, fields[name], cmap="RdBu", vmin=-limit, vmax=limit, shading="auto")
        qlabel = name.replace("freq_relative_change_", "").replace("_pct", "").upper()
        ax.set_title(f"P4K frequency change vs CNTL {qlabel}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.colorbar(mesh, ax=ax, label="%")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def write_method_text(path: Path, args: argparse.Namespace) -> None:
    text = f"""Precipitation extremes were evaluated over {args.region_name} ({args.lon_min:g}-{args.lon_max:g}E, {args.lat_min:g}-{args.lat_max:g}N).
All precipitation values were converted to mm day-1 and negative values were masked. The full PDF is area-time weighted with latitude-dependent grid-cell area. The extreme PDF is conditioned on samples above each experiment's own area-time high-rainfall quantile threshold and normalized within that extreme subset. Local extreme intensity is defined from each grid point's time-series quantiles. Frequency changes use CNTL local quantile thresholds as the fixed baseline: P4K frequency is the fraction of P4K days exceeding the CNTL threshold at the same grid point, and relative change is (P4K-CNTL)/CNTL.
"""
    path.write_text(text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    region_slug = args.region_name.lower().replace(" ", "_")
    bin_edges = np.asarray(args.bin_edges, dtype=np.float64)
    if np.any(np.diff(bin_edges) <= 0):
        raise ValueError("--bin-edges must be strictly increasing.")

    precip = {}
    scales = {}
    for experiment, path in {"CNTL": args.cntl_pr, "P4K": args.p4k_pr}.items():
        print(f"Opening {experiment}: {path}", flush=True)
        precip[experiment], scales[experiment] = open_precip_mm_day(path, args)

    precip["CNTL"], precip["P4K"] = xr.align(precip["CNTL"], precip["P4K"], join="inner")
    area = gridcell_area(precip["CNTL"])

    distributions = []
    extreme_distributions = []
    distribution_metrics = {}
    for experiment, da in precip.items():
        table, metrics = compute_distribution(experiment, da, area, bin_edges, args.tail_thresholds)
        distributions.append(table)
        extreme_distributions.append(
            compute_extreme_distribution(experiment, da, area, bin_edges, args.extreme_pdf_quantiles)
        )
        distribution_metrics[experiment] = metrics

    distribution_df = pd.concat(distributions, ignore_index=True)
    extreme_distribution_df = pd.concat(extreme_distributions, ignore_index=True)
    distribution_csv = args.output_dir / f"cntl_p4k_precip_pdf_{region_slug}.csv"
    extreme_distribution_csv = args.output_dir / f"cntl_p4k_extreme_precip_pdf_{region_slug}.csv"
    distribution_df.to_csv(distribution_csv, index=False)
    extreme_distribution_df.to_csv(extreme_distribution_csv, index=False)

    wide_pdf = distribution_df.pivot(index="bin_center_mm_day", columns="experiment", values="pdf_density").reset_index()
    if {"CNTL", "P4K"}.issubset(wide_pdf.columns):
        wide_pdf["pdf_difference_p4k_minus_cntl"] = wide_pdf["P4K"] - wide_pdf["CNTL"]
        wide_pdf["pdf_relative_change_pct"] = np.where(
            wide_pdf["CNTL"] > 0.0,
            100.0 * (wide_pdf["P4K"] - wide_pdf["CNTL"]) / wide_pdf["CNTL"],
            np.nan,
        )
    wide_pdf.to_csv(args.output_dir / f"cntl_p4k_precip_pdf_comparison_{region_slug}.csv", index=False)

    fields: dict[str, xr.DataArray] = {}
    summary_rows: list[dict[str, object]] = []
    add_summary_row(
        summary_rows,
        "mean_precip_area_time",
        distribution_metrics["CNTL"]["mean_precip_mm_day"],
        distribution_metrics["P4K"]["mean_precip_mm_day"],
        "mm day-1",
        "Area-time mean daily precipitation.",
    )
    for metric in ("p95_area_time_mm_day", "p99_area_time_mm_day", "p999_area_time_mm_day", "max_precip_mm_day"):
        add_summary_row(
            summary_rows,
            metric,
            distribution_metrics["CNTL"][metric],
            distribution_metrics["P4K"][metric],
            "mm day-1",
            "Area-time distribution metric.",
        )
    for threshold in args.tail_thresholds:
        label = threshold_label(threshold)
        for metric_prefix, units, desc in (
            ("area_time_fraction_ge", "fraction", "Area-time frequency above fixed rainfall threshold."),
            ("mean_contribution_ge", "mm day-1", "Mean precipitation contribution above fixed rainfall threshold."),
        ):
            metric = f"{metric_prefix}_{label}_mm_day"
            add_summary_row(summary_rows, metric, distribution_metrics["CNTL"][metric], distribution_metrics["P4K"][metric], units, desc)

    for quantile in args.quantiles:
        qlabel = f"p{int(round(quantile * 100)):02d}"
        cntl_threshold = local_quantile(precip["CNTL"], quantile)
        p4k_threshold = local_quantile(precip["P4K"], quantile)
        threshold_diff = p4k_threshold - cntl_threshold
        threshold_rel = xr.where(cntl_threshold > 0, 100.0 * threshold_diff / cntl_threshold, np.nan)
        fields[f"cntl_{qlabel}_threshold"] = cntl_threshold
        fields[f"p4k_{qlabel}_threshold"] = p4k_threshold
        fields[f"{qlabel}_threshold_difference"] = threshold_diff
        fields[f"{qlabel}_threshold_relative_change_pct"] = threshold_rel

        add_summary_row(
            summary_rows,
            f"local_{qlabel}_threshold_area_mean",
            area_mean(cntl_threshold, area),
            area_mean(p4k_threshold, area),
            "mm day-1",
            f"Area-weighted mean of local {quantile:g} precipitation threshold.",
        )

        cntl_own_intensity = precip["CNTL"].where(precip["CNTL"] >= cntl_threshold).mean("time", skipna=True)
        p4k_own_intensity = precip["P4K"].where(precip["P4K"] >= p4k_threshold).mean("time", skipna=True)
        add_summary_row(
            summary_rows,
            f"mean_intensity_ge_own_{qlabel}",
            area_mean(cntl_own_intensity, area),
            area_mean(p4k_own_intensity, area),
            "mm day-1",
            f"Mean rainfall intensity on days exceeding each experiment's own local {qlabel} threshold.",
        )

        cntl_freq = frequency_ge_threshold(precip["CNTL"], cntl_threshold)
        p4k_freq_fixed = frequency_ge_threshold(precip["P4K"], cntl_threshold)
        freq_rel = 100.0 * relative_change(p4k_freq_fixed, cntl_freq)
        fields[f"cntl_freq_ge_cntl_{qlabel}"] = cntl_freq
        fields[f"p4k_freq_ge_cntl_{qlabel}"] = p4k_freq_fixed
        fields[f"freq_relative_change_{qlabel}_pct"] = freq_rel
        add_summary_row(
            summary_rows,
            f"frequency_ge_cntl_{qlabel}",
            area_mean(cntl_freq, area),
            area_mean(p4k_freq_fixed, area),
            "fraction",
            f"Frequency exceeding the CNTL local {qlabel} threshold; P4K uses the same CNTL threshold.",
        )

        p4k_fixed_intensity = precip["P4K"].where(precip["P4K"] >= cntl_threshold).mean("time", skipna=True)
        add_summary_row(
            summary_rows,
            f"mean_intensity_ge_cntl_{qlabel}",
            area_mean(cntl_own_intensity, area),
            area_mean(p4k_fixed_intensity, area),
            "mm day-1",
            f"Mean rainfall intensity on days exceeding the CNTL local {qlabel} threshold.",
        )

    fields_ds = xr.Dataset(fields)
    fields_ds.attrs.update(
        {
            "region_name": args.region_name,
            "lon_min": args.lon_min,
            "lon_max": args.lon_max,
            "lat_min": args.lat_min,
            "lat_max": args.lat_max,
            "cntl_pr": str(args.cntl_pr),
            "p4k_pr": str(args.p4k_pr),
            "cntl_scale_to_mm_day": scales["CNTL"],
            "p4k_scale_to_mm_day": scales["P4K"],
        }
    )
    fields_nc = args.output_dir / f"cntl_p4k_precip_extreme_fields_{region_slug}.nc"
    fields_ds.to_netcdf(fields_nc)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = args.output_dir / f"cntl_p4k_precip_extreme_summary_{region_slug}.csv"
    summary_df.to_csv(summary_csv, index=False)

    pdf_png = args.output_dir / f"cntl_p4k_precip_pdf_{region_slug}.png"
    extreme_pdf_png = args.output_dir / f"cntl_p4k_extreme_precip_pdf_{region_slug}.png"
    freq_png = args.output_dir / f"cntl_p4k_precip_frequency_change_{region_slug}.png"
    plot_pdf(distribution_df, summary_df, pdf_png)
    plot_extreme_pdf(extreme_distribution_df, extreme_pdf_png)
    plot_frequency_maps(fields_ds, freq_png)
    method_txt = args.output_dir / f"cntl_p4k_precip_method_{region_slug}.txt"
    write_method_text(method_txt, args)

    print(f"Wrote PDF table: {distribution_csv}")
    print(f"Wrote extreme PDF table: {extreme_distribution_csv}")
    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote fields: {fields_nc}")
    print(f"Wrote figures: {pdf_png}, {extreme_pdf_png}, {freq_png}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
