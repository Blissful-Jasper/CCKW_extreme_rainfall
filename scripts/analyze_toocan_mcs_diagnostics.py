#!/usr/bin/env python3
"""Compute three annual precipitation diagnostics from TOOCAN DCS masks.

The calculation uses daily 20-minute precipitation and TOOCAN ``DCS_number``
masks on the same regular grid.  A local wet-sample P99 field defines extreme
precipitation.  Months are processed independently so they can run in parallel
and be resumed safely.
"""

from __future__ import annotations

import argparse
import calendar
import os
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import xarray as xr


SECONDS_PER_DAY = np.float32(86400.0)
SAMPLES_PER_DAY = 72.0
ANALYSIS_VERSION = "1"


@dataclass(frozen=True)
class Paths:
    project: Path
    mask_root: Path
    precipitation_root: Path
    p99_file: Path
    partial_root: Path
    annual_file: Path
    figure_png: Path
    figure_pdf: Path


@dataclass(frozen=True)
class MonthTask:
    paths: Paths
    experiment: str
    year: int
    month: int
    lat_min: float
    lat_max: float
    time_chunk: int
    overwrite: bool


def build_paths(project: Path, experiment: str, year: int) -> Paths:
    stem = f"{experiment}_toocan_mcs_diagnostics_{year}_15s15n"
    output_root = project / "data" / "toocan_mcs_diagnostics" / experiment / str(year)
    figure_root = project / "figures" / "toocan_mcs_diagnostics"
    return Paths(
        project=project,
        mask_root=(
            Path("/work/mh1498/m301257/toocan/toocan-python/outputs")
            / "C5_masks_nonoverlap"
            / experiment
            / str(year)
        ),
        precipitation_root=(
            project
            / "data"
            / "mcs_input"
            / experiment
            / "PT20M_R02B08_hpz8_CDO"
            / str(year)
        ),
        p99_file=(
            project
            / "data"
            / "extreme_pre_20min"
            / f"pr_p99_wet_{year}_regular_0p1deg.nc"
        ),
        partial_root=output_root / "monthly",
        annual_file=output_root / f"{stem}.nc",
        figure_png=figure_root / f"{stem}.png",
        figure_pdf=figure_root / f"{stem}.pdf",
    )


def dates_in_month(year: int, month: int) -> list[date]:
    return [
        date(year, month, day)
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
    ]


def daily_files(paths: Paths, experiment: str, day: date) -> tuple[Path, Path]:
    stamp = day.strftime("%Y%m%d")
    mask = (
        paths.mask_root
        / day.strftime("%Y_%m_%d")
        / f"ToocanCloudMask_{stamp}.nc"
    )
    precipitation = (
        paths.precipitation_root
        / day.strftime("%m")
        / (
            f"{experiment}_PT20M_R02B08_hpz8_CDO_pr_rlut_"
            f"0p1deg_30S_30N_{stamp}.nc"
        )
    )
    return mask, precipitation


def latitude_slice(latitude: np.ndarray, lat_min: float, lat_max: float) -> slice:
    indices = np.flatnonzero(
        (latitude >= lat_min - 1.0e-6) & (latitude <= lat_max + 1.0e-6)
    )
    if indices.size == 0 or not np.all(np.diff(indices) == 1):
        raise ValueError("requested latitude range is absent or non-contiguous")
    return slice(int(indices[0]), int(indices[-1]) + 1)


def validate_grid(
    mask: xr.Dataset,
    precipitation: xr.Dataset,
    p99: xr.DataArray,
    lat_slice: slice,
) -> tuple[np.ndarray, np.ndarray]:
    if "DCS_number" not in mask or "pr" not in precipitation:
        raise KeyError("expected DCS_number in mask and pr in precipitation")
    if mask["DCS_number"].dims != ("time", "y", "x"):
        raise ValueError("unexpected TOOCAN DCS_number dimensions")
    if precipitation["pr"].dims != ("time", "lat", "lon"):
        raise ValueError("unexpected precipitation dimensions")
    if mask.sizes["time"] != 72 or precipitation.sizes["time"] != 72:
        raise ValueError("each daily input must contain 72 time steps")
    if not np.array_equal(mask.time.values, precipitation.time.values):
        raise ValueError("TOOCAN and precipitation time axes differ")

    lat = precipitation.lat.values[lat_slice]
    lon = precipitation.lon.values
    mask_lat = mask.latitude.isel(y=lat_slice, x=0).values
    mask_lon = mask.longitude.isel(y=0).values
    if not np.allclose(mask_lat, lat, atol=1.0e-6, rtol=0.0):
        raise ValueError("TOOCAN and precipitation latitudes differ")
    if not np.allclose(mask_lon, lon, atol=1.0e-6, rtol=0.0):
        raise ValueError("TOOCAN and precipitation longitudes differ")
    if p99.shape != (lat.size, lon.size):
        raise ValueError("P99 and analysis-grid shapes differ")
    if not np.allclose(p99.lat.values, lat, atol=1.0e-5, rtol=0.0):
        raise ValueError("P99 and precipitation latitudes differ")
    # P99 coordinates are stored as float32 whereas the CDO grid is float64;
    # their maximum rounding difference is about 1.2e-5 degrees.
    if not np.allclose(p99.lon.values, lon, atol=2.0e-5, rtol=0.0):
        raise ValueError("P99 and precipitation longitudes differ")
    return lat, lon


def atomic_netcdf(dataset: xr.Dataset, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    encoding: dict[str, dict[str, object]] = {}
    for name, variable in dataset.data_vars.items():
        item: dict[str, object] = {"zlib": True, "complevel": 4, "shuffle": True}
        if variable.ndim == 2:
            item["chunksizes"] = (
                min(151, variable.sizes["lat"]),
                min(600, variable.sizes["lon"]),
            )
        encoding[name] = item
    try:
        dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def partial_file(paths: Paths, year: int, month: int) -> Path:
    return paths.partial_root / f"toocan_sums_{year}{month:02d}.nc"


def partial_is_compatible(path: Path, task: MonthTask) -> bool:
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path, decode_times=False) as dataset:
            return (
                dataset.attrs.get("analysis_version") == ANALYSIS_VERSION
                and int(dataset.attrs.get("year", -1)) == task.year
                and int(dataset.attrs.get("month", -1)) == task.month
                and np.isclose(dataset.attrs.get("lat_min", np.nan), task.lat_min)
                and np.isclose(dataset.attrs.get("lat_max", np.nan), task.lat_max)
            )
    except (OSError, ValueError):
        return False


def compute_month(task: MonthTask) -> tuple[int, str]:
    output = partial_file(task.paths, task.year, task.month)
    if not task.overwrite and partial_is_compatible(output, task):
        return task.month, "cached"

    with xr.open_dataset(task.paths.p99_file) as threshold_dataset:
        p99_da = threshold_dataset["precipitation_p99"].sel(
            lat=slice(task.lat_min - 1.0e-6, task.lat_max + 1.0e-6)
        ).load()
    p99 = p99_da.values.astype("float32", copy=False)

    shape = p99.shape
    total_pr_sum = np.zeros(shape, dtype="float64")
    mcs_pr_sum = np.zeros(shape, dtype="float64")
    total_extreme_pr_sum = np.zeros(shape, dtype="float64")
    mcs_extreme_pr_sum = np.zeros(shape, dtype="float64")
    valid_count = np.zeros(shape, dtype="uint32")
    mcs_count = np.zeros(shape, dtype="uint32")
    time_count = 0
    output_lat: np.ndarray | None = None
    output_lon: np.ndarray | None = None

    for day in dates_in_month(task.year, task.month):
        mask_path, precipitation_path = daily_files(task.paths, task.experiment, day)
        with xr.open_dataset(mask_path, mask_and_scale=False) as mask_dataset, xr.open_dataset(
            precipitation_path, drop_variables=["rlut"]
        ) as precipitation_dataset:
            full_lat = precipitation_dataset.lat.values
            lat_slice = latitude_slice(full_lat, task.lat_min, task.lat_max)
            output_lat, output_lon = validate_grid(
                mask_dataset, precipitation_dataset, p99_da, lat_slice
            )

            for start in range(0, 72, task.time_chunk):
                stop = min(start + task.time_chunk, 72)
                pr = precipitation_dataset["pr"].isel(
                    time=slice(start, stop), lat=lat_slice
                ).values.astype("float32", copy=False)
                labels = mask_dataset["DCS_number"].isel(
                    time=slice(start, stop), y=lat_slice
                ).values

                valid = np.isfinite(pr)
                mcs = (labels > 0) & valid
                pr_mm_day = pr * SECONDS_PER_DAY
                extreme = valid & (pr_mm_day > p99[None, :, :])

                total_pr_sum += np.where(valid, pr_mm_day, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_pr_sum += np.where(mcs, pr_mm_day, 0.0).sum(
                    axis=0, dtype="float64"
                )
                total_extreme_pr_sum += np.where(extreme, pr_mm_day, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_extreme_pr_sum += np.where(extreme & mcs, pr_mm_day, 0.0).sum(
                    axis=0, dtype="float64"
                )
                valid_count += valid.sum(axis=0, dtype="uint32")
                mcs_count += mcs.sum(axis=0, dtype="uint32")
                time_count += stop - start

    if output_lat is None or output_lon is None:
        raise RuntimeError("month contains no input days")

    partial = xr.Dataset(
        data_vars={
            "total_pr_rate_sum": (("lat", "lon"), total_pr_sum),
            "mcs_pr_rate_sum": (("lat", "lon"), mcs_pr_sum),
            "total_extreme_pr_rate_sum": (("lat", "lon"), total_extreme_pr_sum),
            "mcs_extreme_pr_rate_sum": (("lat", "lon"), mcs_extreme_pr_sum),
            "valid_pr_count": (("lat", "lon"), valid_count),
            "mcs_count": (("lat", "lon"), mcs_count),
        },
        coords={"lat": output_lat, "lon": output_lon},
        attrs={
            "analysis_version": ANALYSIS_VERSION,
            "experiment": task.experiment,
            "year": task.year,
            "month": task.month,
            "lat_min": task.lat_min,
            "lat_max": task.lat_max,
            "time_count": time_count,
            "mask_definition": "TOOCAN DCS_number > 0",
            "extreme_definition": "pr > local wet-sample P99",
        },
    )
    atomic_netcdf(partial, output)
    return task.month, "computed"


def safe_percentage(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    return xr.where(denominator > 0, numerator / denominator * 100.0, np.nan)


def finalize(paths: Paths, experiment: str, year: int) -> xr.Dataset:
    monthly_files = [partial_file(paths, year, month) for month in range(1, 13)]
    missing = [path for path in monthly_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing monthly partials: {missing}")

    combined: xr.Dataset | None = None
    time_count = 0
    for path in monthly_files:
        with xr.open_dataset(path) as source:
            loaded = source.load()
            time_count += int(source.attrs["time_count"])
        combined = loaded if combined is None else combined + loaded
    assert combined is not None

    expected = (366 if calendar.isleap(year) else 365) * int(SAMPLES_PER_DAY)
    if time_count != expected:
        raise ValueError(f"expected {expected} time steps, found {time_count}")

    mcs_fraction = safe_percentage(combined.mcs_pr_rate_sum, combined.total_pr_rate_sum)
    mcs_extreme_fraction = safe_percentage(
        combined.mcs_extreme_pr_rate_sum, combined.total_extreme_pr_rate_sum
    )
    mcs_frequency = safe_percentage(combined.mcs_count, combined.valid_pr_count)

    for name, field in {
        "MCS precipitation fraction": mcs_fraction,
        "MCS extreme-precipitation fraction": mcs_extreme_fraction,
        "MCS occurrence frequency": mcs_frequency,
    }.items():
        values = field.values[np.isfinite(field.values)]
        if values.size and (values.min() < -1.0e-7 or values.max() > 100.0 + 1.0e-7):
            raise ValueError(f"{name} lies outside 0..100%")

    with xr.open_dataset(paths.p99_file) as threshold_dataset:
        p99 = threshold_dataset.precipitation_p99.sel(
            lat=slice(float(combined.lat.min()) - 1.0e-6, float(combined.lat.max()) + 1.0e-6)
        ).load()
        p99 = p99.assign_coords(lat=combined.lat, lon=combined.lon)

    annual = xr.Dataset(
        data_vars={
            "mcs_pr_fraction_pct": mcs_fraction,
            "mcs_fraction_of_extreme_precipitation_pct": mcs_extreme_fraction,
            "mcs_frequency_pct": mcs_frequency,
            "total_precipitation_amount": combined.total_pr_rate_sum / SAMPLES_PER_DAY,
            "mcs_precipitation_amount": combined.mcs_pr_rate_sum / SAMPLES_PER_DAY,
            "total_extreme_precipitation_amount": (
                combined.total_extreme_pr_rate_sum / SAMPLES_PER_DAY
            ),
            "mcs_extreme_precipitation_amount": (
                combined.mcs_extreme_pr_rate_sum / SAMPLES_PER_DAY
            ),
            "valid_pr_count": combined.valid_pr_count,
            "mcs_count": combined.mcs_count,
            "precipitation_p99": p99,
        },
        coords={"lat": combined.lat, "lon": combined.lon},
        attrs={
            "analysis_version": ANALYSIS_VERSION,
            "title": f"{year} TOOCAN MCS precipitation diagnostics",
            "experiment": experiment,
            "year": year,
            "time_count": time_count,
            "time_step_minutes": 20,
            "mask_source": str(paths.mask_root),
            "mask_definition": "DCS_number > 0",
            "precipitation_source": str(paths.precipitation_root),
            "extreme_threshold_source": str(paths.p99_file),
            "extreme_definition": "pr > local P99 of wet samples (pr > 0.1 mm day-1)",
        },
    )
    annual.mcs_pr_fraction_pct.attrs.update(
        long_name="TOOCAN MCS-associated precipitation fraction",
        units="%",
        formula="100 * sum(pr where DCS_number > 0) / sum(pr)",
    )
    annual.mcs_fraction_of_extreme_precipitation_pct.attrs.update(
        long_name="TOOCAN MCS-associated fraction of extreme precipitation amount",
        units="%",
        formula="100 * sum(pr where pr > P99 and DCS_number > 0) / sum(pr where pr > P99)",
    )
    annual.mcs_frequency_pct.attrs.update(
        long_name="TOOCAN MCS occurrence frequency",
        units="%",
        formula="100 * count(DCS_number > 0 and valid pr) / count(valid pr)",
    )
    for name in [
        "total_precipitation_amount",
        "mcs_precipitation_amount",
        "total_extreme_precipitation_amount",
        "mcs_extreme_precipitation_amount",
    ]:
        annual[name].attrs["units"] = "mm"
    annual.precipitation_p99.attrs.update(units="mm day-1")
    atomic_netcdf(annual, paths.annual_file)
    return annual


def domain_ratio(numerator: xr.DataArray, denominator: xr.DataArray) -> float:
    weights = np.cos(np.deg2rad(numerator.lat.values))[:, None]
    return float(
        np.nansum(numerator.values * weights)
        / np.nansum(denominator.values * weights)
        * 100.0
    )


def plot_diagnostics(dataset: xr.Dataset, paths: Paths, year: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
    from cartopy.util import add_cyclic_point

    projection = ccrs.PlateCarree(central_longitude=180)
    data_crs = ccrs.PlateCarree()
    fraction_levels = np.arange(0, 101, 10)
    frequency_levels = np.arange(0, 18, 2)
    panels = [
        (
            dataset.mcs_pr_fraction_pct,
            "(a) TOOCAN MCS fraction of total precipitation",
            fraction_levels,
            "TOOCAN MCS-associated / total precipitation (%)",
        ),
        (
            dataset.mcs_fraction_of_extreme_precipitation_pct,
            "(b) TOOCAN MCS fraction of extreme precipitation",
            fraction_levels,
            "TOOCAN MCS-associated / total extreme precipitation (%)",
        ),
        (
            dataset.mcs_frequency_pct,
            "(c) TOOCAN MCS occurrence frequency",
            frequency_levels,
            "TOOCAN MCS occurrence frequency (%)",
        ),
    ]
    cmap = plt.get_cmap("RdYlBu_r")

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(18, 10),
        subplot_kw={"projection": projection},
        constrained_layout=True,
    )
    for ax, (field, title, levels, colorbar_label) in zip(axes, panels):
        cyclic, cyclic_lon = add_cyclic_point(field.values, coord=field.lon.values)
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)
        artist = ax.pcolormesh(
            cyclic_lon,
            field.lat.values,
            cyclic,
            cmap=cmap,
            norm=norm,
            shading="auto",
            rasterized=True,
            transform=data_crs,
        )
        ax.set_extent([0.0, 359.999, float(field.lat.min()), float(field.lat.max())], crs=data_crs)
        ax.add_feature(cfeature.LAND, facecolor="none", edgecolor="black", linewidth=0.35)
        ax.coastlines(linewidth=0.45)
        ax.set_xticks(np.arange(0, 360, 60), crs=data_crs)
        ax.set_yticks([-15, 0, 15], crs=data_crs)
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.gridlines(linewidth=0.35, color="gray", alpha=0.5, linestyle=":")
        ax.set_title(title, fontsize=14, loc="left")
        colorbar = fig.colorbar(
            artist,
            ax=ax,
            orientation="horizontal",
            pad=0.10,
            shrink=0.78,
            aspect=45,
            ticks=levels,
            extend="max",
        )
        colorbar.set_label(colorbar_label)

    fig.suptitle(f"{year} CNTL TOOCAN MCS diagnostics", fontsize=17)
    paths.figure_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figure_png, dpi=200, bbox_inches="tight")
    fig.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(fig)


def check_inputs(paths: Paths, experiment: str, year: int, lat_min: float, lat_max: float) -> None:
    pairs = [
        daily_files(paths, experiment, day)
        for month in range(1, 13)
        for day in dates_in_month(year, month)
    ]
    missing = [path for pair in pairs for path in pair if not path.is_file()]
    if not paths.p99_file.is_file():
        missing.append(paths.p99_file)
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        raise FileNotFoundError(f"missing {len(missing)} input files:\n{preview}")

    with xr.open_dataset(paths.p99_file) as threshold_dataset:
        p99 = threshold_dataset.precipitation_p99.sel(
            lat=slice(lat_min - 1.0e-6, lat_max + 1.0e-6)
        ).load()
    for mask_path, precipitation_path in (pairs[0], pairs[-1]):
        with xr.open_dataset(mask_path, mask_and_scale=False) as mask, xr.open_dataset(
            precipitation_path, drop_variables=["rlut"]
        ) as precipitation:
            lat_slice = latitude_slice(precipitation.lat.values, lat_min, lat_max)
            validate_grid(mask, precipitation, p99, lat_slice)
            sample_pr = precipitation.pr.isel(time=0, lat=lat_slice).values * SECONDS_PER_DAY
            sample_mask = mask.DCS_number.isel(time=0, y=lat_slice).values > 0
            _ = np.count_nonzero(np.isfinite(sample_pr) & sample_mask & (sample_pr > p99.values))
    print(f"validated {len(pairs)} daily TOOCAN/precipitation pairs")
    print(f"analysis grid: {p99.sizes['lat']} lat x {p99.sizes['lon']} lon")
    print("formulas:")
    print("  100 * sum(pr within DCS_number > 0) / sum(pr)")
    print("  100 * sum(extreme pr within DCS_number > 0) / sum(extreme pr)")
    print("  100 * count(DCS_number > 0) / count(valid time)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--experiment", default="cntl")
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--lat-min", type=float, default=-15.0)
    parser.add_argument("--lat-max", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--time-chunk", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.time_chunk < 1 or args.time_chunk > 72:
        raise ValueError("time-chunk must lie between 1 and 72")
    paths = build_paths(args.project.resolve(), args.experiment, args.year)
    check_inputs(paths, args.experiment, args.year, args.lat_min, args.lat_max)
    if args.check_only:
        return

    paths.partial_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        MonthTask(
            paths=paths,
            experiment=args.experiment,
            year=args.year,
            month=month,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            time_chunk=args.time_chunk,
            overwrite=args.overwrite,
        )
        for month in range(1, 13)
    ]
    workers = min(max(1, args.workers), len(tasks))
    if workers == 1:
        results = [compute_month(task) for task in tasks]
        for month, status in results:
            print(f"month {month:02d}: {status}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(compute_month, task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), 1):
                month, status = future.result()
                print(f"months {completed:02d}/12: {month:02d} {status}", flush=True)

    annual = finalize(paths, args.experiment, args.year)
    plot_diagnostics(annual, paths, args.year)
    print(f"annual NetCDF: {paths.annual_file}")
    print(f"figure PNG  : {paths.figure_png}")
    print(f"figure PDF  : {paths.figure_pdf}")
    print(
        "domain MCS precipitation fraction: "
        f"{domain_ratio(annual.mcs_precipitation_amount, annual.total_precipitation_amount):.3f}%"
    )
    print(
        "domain MCS extreme-precipitation fraction: "
        f"{domain_ratio(annual.mcs_extreme_precipitation_amount, annual.total_extreme_precipitation_amount):.3f}%"
    )
    print(f"mean MCS occurrence frequency: {float(annual.mcs_frequency_pct.mean()):.3f}%")


if __name__ == "__main__":
    main()
