#!/usr/bin/env python3
"""Compute and plot the annual MCS-associated precipitation fraction.

The calculation is performed in restartable monthly pieces.  Each worker reads
one day at a time and reduces the 72 20-minute fields to two 2-D sums, so the
full year is never concatenated in memory.
"""

from __future__ import annotations

import argparse
import calendar
import contextlib
import multiprocessing
import os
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


ANALYSIS_VERSION = "1"
SECONDS_PER_20_MINUTES = 1200.0


@dataclass(frozen=True)
class Paths:
    project: Path
    mcs_daily: Path
    precipitation_daily: Path
    partials: Path
    annual: Path
    figure_png: Path
    figure_pdf: Path


def analysis_paths(project: Path, experiment: str, year: int) -> Paths:
    output = project / "data" / "mcs_pr_fraction" / experiment / str(year)
    figure = project / "figures" / "mcs_precipitation_fraction"
    stem = f"{experiment}_mcs_precipitation_fraction_{year}_15s15n"
    return Paths(
        project=project,
        mcs_daily=project / "data" / "mcs_pr" / experiment / str(year),
        precipitation_daily=(
            project
            / "data"
            / "mcs_input"
            / experiment
            / "PT20M_R02B08_hpz8_CDO"
            / str(year)
        ),
        partials=output / "monthly",
        annual=output / f"{stem}.nc",
        figure_png=figure / f"{stem}.png",
        figure_pdf=figure / f"{stem}.pdf",
    )


def month_dates(year: int, month: int) -> list[date]:
    return [
        date(year, month, day)
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
    ]


def region_name(lat_min: float, lat_max: float) -> str:
    return f"{abs(lat_min):g}s{abs(lat_max):g}n".replace(".", "p")


def daily_paths(
    paths: Paths,
    experiment: str,
    day: date,
    lat_min: float,
    lat_max: float,
) -> tuple[Path, Path]:
    stamp = day.strftime("%Y%m%d")
    mcs = paths.mcs_daily / (
        f"{experiment}_mcs_pr_{stamp}_{region_name(lat_min, lat_max)}.nc"
    )
    precipitation = paths.precipitation_daily / day.strftime("%m") / (
        f"{experiment}_PT20M_R02B08_hpz8_CDO_"
        f"pr_rlut_0p1deg_30S_30N_{stamp}.nc"
    )
    return mcs, precipitation


@contextlib.contextmanager
def quiet_file_probe():
    """Suppress a site-specific, harmless missing-getfattr shell message."""

    saved_stderr = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)


def open_dataset(path: Path, **kwargs: object) -> xr.Dataset:
    with quiet_file_probe():
        return xr.open_dataset(path, **kwargs)


def atomic_netcdf(dataset: xr.Dataset, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    encoding = {
        name: {
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "chunksizes": (
                min(151, dataset.sizes["lat"]),
                min(900, dataset.sizes["lon"]),
            ),
        }
        for name in dataset.data_vars
    }
    dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(output)


def partial_path(paths: Paths, year: int, month: int) -> Path:
    return paths.partials / f"mcs_precipitation_sums_{year}{month:02d}.nc"


def compatible_partial(
    path: Path,
    experiment: str,
    year: int,
    month: int,
    lat_min: float,
    lat_max: float,
) -> bool:
    if not path.is_file():
        return False
    try:
        with open_dataset(path, decode_times=False) as dataset:
            return (
                {"mcs_precipitation_amount", "total_precipitation_amount"}
                <= set(dataset.data_vars)
                and dataset.attrs.get("analysis_version") == ANALYSIS_VERSION
                and dataset.attrs.get("experiment") == experiment
                and int(dataset.attrs.get("year", -1)) == year
                and int(dataset.attrs.get("month", -1)) == month
                and np.isclose(float(dataset.attrs.get("lat_min", np.nan)), lat_min)
                and np.isclose(float(dataset.attrs.get("lat_max", np.nan)), lat_max)
            )
    except Exception:
        return False


def validate_daily_inputs(
    paths: Paths,
    experiment: str,
    year: int,
    lat_min: float,
    lat_max: float,
    months: list[int] | None = None,
) -> list[tuple[Path, Path]]:
    selected_months = months or list(range(1, 13))
    pairs = [
        daily_paths(paths, experiment, day, lat_min, lat_max)
        for month in selected_months
        for day in month_dates(year, month)
    ]
    missing = [path for pair in pairs for path in pair if not path.is_file()]
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        suffix = "" if len(missing) <= 10 else f"\n... and {len(missing) - 10} more"
        raise FileNotFoundError(f"missing {len(missing)} daily input file(s):\n{preview}{suffix}")
    return pairs


def validate_time_axis(mcs: xr.Dataset, precipitation: xr.Dataset, source: Path) -> None:
    if mcs.sizes.get("time") != 72 or precipitation.sizes.get("time") != 72:
        raise ValueError(f"expected 72 time steps: {source}")
    if not np.array_equal(mcs.time.values, precipitation.time.values):
        raise ValueError(f"MCS and precipitation times differ: {source}")
    differences = np.diff(precipitation.time.values).astype("timedelta64[s]").astype(int)
    if differences.size and not np.all(differences == int(SECONDS_PER_20_MINUTES)):
        raise ValueError(f"time step is not uniformly 20 minutes: {source}")


def compute_month(task: dict[str, object]) -> dict[str, object]:
    project = Path(str(task["project"]))
    experiment = str(task["experiment"])
    year = int(task["year"])
    month = int(task["month"])
    lat_min = float(task["lat_min"])
    lat_max = float(task["lat_max"])
    time_chunk = int(task["time_chunk"])
    overwrite = bool(task["overwrite"])
    paths = analysis_paths(project, experiment, year)
    output = partial_path(paths, year, month)
    if not overwrite and compatible_partial(
        output, experiment, year, month, lat_min, lat_max
    ):
        return {"month": month, "status": "cached"}

    mcs_sum: np.ndarray | None = None
    total_sum: np.ndarray | None = None
    valid_count: np.ndarray | None = None
    latitude: np.ndarray | None = None
    longitude: np.ndarray | None = None
    time_count = 0

    for day in month_dates(year, month):
        mcs_path, precipitation_path = daily_paths(
            paths, experiment, day, lat_min, lat_max
        )
        with open_dataset(mcs_path) as mcs, open_dataset(
            precipitation_path, drop_variables=["rlut"]
        ) as precipitation:
            validate_time_axis(mcs, precipitation, mcs_path)
            total = precipitation["pr"].sel(
                lat=slice(lat_min - 1e-6, lat_max + 1e-6)
            )
            masked = mcs["mcs_pr"]
            if total.shape != masked.shape:
                raise ValueError(
                    f"grid shape differs: total={total.shape}, MCS={masked.shape}, {day}"
                )
            if not np.allclose(total.lat.values, masked.lat.values):
                raise ValueError(f"latitude differs: {day}")
            if not np.allclose(total.lon.values, masked.lon.values):
                raise ValueError(f"longitude differs: {day}")

            if mcs_sum is None:
                shape = (masked.sizes["lat"], masked.sizes["lon"])
                mcs_sum = np.zeros(shape, dtype="float64")
                total_sum = np.zeros(shape, dtype="float64")
                valid_count = np.zeros(shape, dtype="uint32")
                latitude = masked.lat.values.copy()
                longitude = masked.lon.values.copy()
            elif not (
                np.array_equal(latitude, masked.lat.values)
                and np.array_equal(longitude, masked.lon.values)
            ):
                raise ValueError(f"grid changed within month: {day}")

            assert mcs_sum is not None
            assert total_sum is not None
            assert valid_count is not None
            for start in range(0, masked.sizes["time"], time_chunk):
                stop = min(start + time_chunk, masked.sizes["time"])
                total_values = total.isel(time=slice(start, stop)).values
                mcs_values = masked.isel(time=slice(start, stop)).values
                valid = np.isfinite(total_values)
                total_sum += np.where(valid, total_values, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_sum += np.where(np.isfinite(mcs_values), mcs_values, 0.0).sum(
                    axis=0, dtype="float64"
                )
                valid_count += valid.sum(axis=0, dtype="uint32")
                del total_values, mcs_values, valid
            time_count += masked.sizes["time"]

    assert mcs_sum is not None
    assert total_sum is not None
    assert valid_count is not None
    assert latitude is not None
    assert longitude is not None
    monthly = xr.Dataset(
        data_vars={
            "mcs_precipitation_amount": (
                ("lat", "lon"), mcs_sum * SECONDS_PER_20_MINUTES
            ),
            "total_precipitation_amount": (
                ("lat", "lon"), total_sum * SECONDS_PER_20_MINUTES
            ),
            "total_precipitation_valid_count": (("lat", "lon"), valid_count),
        },
        coords={"lat": latitude, "lon": longitude},
        attrs={
            "analysis_version": ANALYSIS_VERSION,
            "experiment": experiment,
            "year": year,
            "month": month,
            "lat_min": lat_min,
            "lat_max": lat_max,
            "time_count": time_count,
            "time_step_seconds": SECONDS_PER_20_MINUTES,
        },
    )
    monthly["mcs_precipitation_amount"].attrs.update(
        long_name="monthly MCS-associated precipitation amount", units="kg m-2"
    )
    monthly["total_precipitation_amount"].attrs.update(
        long_name="monthly total precipitation amount", units="kg m-2"
    )
    monthly["total_precipitation_valid_count"].attrs.update(
        long_name="number of valid total-precipitation time steps", units="1"
    )
    atomic_netcdf(monthly, output)
    return {"month": month, "status": "computed"}


def command_plan(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project, args.experiment, args.year)
    pairs = validate_daily_inputs(
        paths, args.experiment, args.year, args.lat_min, args.lat_max
    )
    with open_dataset(pairs[0][0]) as mcs, open_dataset(
        pairs[0][1], drop_variables=["rlut"]
    ) as precipitation:
        validate_time_axis(mcs, precipitation, pairs[0][0])
        total = precipitation["pr"].sel(
            lat=slice(args.lat_min - 1e-6, args.lat_max + 1e-6)
        )
        if total.shape != mcs["mcs_pr"].shape:
            raise ValueError("first-day MCS and total-precipitation grids differ")
        shape = total.shape
    print(f"inputs       : {len(pairs)} complete daily pairs")
    print(f"daily shape  : {shape} (time, lat, lon)")
    print(f"formula      : 100 * sum(mcs_pr, MCS outside = 0) / sum(total pr)")
    print(f"annual output: {paths.annual}")
    print(f"figure       : {paths.figure_png}")


def command_compute(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project, args.experiment, args.year)
    months = args.months or list(range(1, 13))
    validate_daily_inputs(
        paths,
        args.experiment,
        args.year,
        args.lat_min,
        args.lat_max,
        months,
    )
    tasks = [
        {
            "project": str(args.project),
            "experiment": args.experiment,
            "year": args.year,
            "month": month,
            "lat_min": args.lat_min,
            "lat_max": args.lat_max,
            "time_chunk": args.time_chunk,
            "overwrite": args.overwrite,
        }
        for month in months
    ]
    workers = min(max(1, args.workers), len(tasks))
    paths.partials.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        for completed, task in enumerate(tasks, 1):
            result = compute_month(task)
            print(
                f"months {completed}/{len(tasks)}: "
                f"{int(result['month']):02d} {result['status']}",
                flush=True,
            )
        return

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = [executor.submit(compute_month, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(
                f"months {completed}/{len(tasks)}: "
                f"{int(result['month']):02d} {result['status']}",
                flush=True,
            )


def command_finalize(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project, args.experiment, args.year)
    partials = [partial_path(paths, args.year, month) for month in range(1, 13)]
    missing = [path for path in partials if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing monthly partial(s): " + ", ".join(path.name for path in missing)
        )

    summed: xr.Dataset | None = None
    time_count = 0
    for month, path in enumerate(partials, 1):
        if not compatible_partial(
            path,
            args.experiment,
            args.year,
            month,
            args.lat_min,
            args.lat_max,
        ):
            raise ValueError(f"incompatible monthly partial: {path}")
        with open_dataset(path) as source:
            loaded = source.load()
            time_count += int(source.attrs["time_count"])
        summed = loaded if summed is None else summed + loaded
    assert summed is not None

    expected_time_count = len(
        [day for month in range(1, 13) for day in month_dates(args.year, month)]
    ) * 72
    if time_count != expected_time_count:
        raise ValueError(
            f"expected {expected_time_count} time steps, found {time_count}"
        )

    numerator = summed["mcs_precipitation_amount"]
    denominator = summed["total_precipitation_amount"]
    tolerance = np.maximum(np.abs(denominator) * 1e-7, 1e-10)
    if bool((numerator > denominator + tolerance).any()):
        raise ValueError("MCS precipitation exceeds total precipitation")
    fraction = xr.where(denominator > 0, numerator / denominator * 100.0, np.nan)
    fraction = fraction.rename("mcs_precipitation_fraction")
    finite = fraction.values[np.isfinite(fraction.values)]
    if finite.size and (finite.min() < -1e-7 or finite.max() > 100.0 + 1e-7):
        raise ValueError("MCS precipitation fraction lies outside 0..100%")

    annual = xr.Dataset(
        data_vars={
            "mcs_precipitation_fraction": fraction,
            "mcs_precipitation_amount": numerator,
            "total_precipitation_amount": denominator,
            "total_precipitation_valid_count": summed[
                "total_precipitation_valid_count"
            ],
        },
        attrs={
            "analysis_version": ANALYSIS_VERSION,
            "title": f"{args.year} MCS-associated precipitation fraction",
            "experiment": args.experiment,
            "year": args.year,
            "lat_min": args.lat_min,
            "lat_max": args.lat_max,
            "time_count": time_count,
            "time_step_seconds": SECONDS_PER_20_MINUTES,
            "formula": (
                "100 * sum(mcs_pr with MCS-exterior missing values treated as 0) "
                "/ sum(total pr)"
            ),
        },
    )
    annual["mcs_precipitation_fraction"].attrs.update(
        long_name="MCS-associated precipitation fraction",
        units="%",
        valid_min=0.0,
        valid_max=100.0,
    )
    annual["mcs_precipitation_amount"].attrs.update(
        long_name="annual MCS-associated precipitation amount", units="kg m-2"
    )
    annual["total_precipitation_amount"].attrs.update(
        long_name="annual total precipitation amount", units="kg m-2"
    )
    annual["total_precipitation_valid_count"].attrs.update(
        long_name="number of valid total-precipitation time steps", units="1"
    )
    atomic_netcdf(annual, paths.annual)
    print(f"saved annual result: {paths.annual}")
    if finite.size:
        print(
            "finite fraction range: "
            f"{float(finite.min()):.3f}% .. {float(finite.max()):.3f}%"
        )


def command_plot(args: argparse.Namespace) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
    from cartopy.util import add_cyclic_point

    paths = analysis_paths(args.project, args.experiment, args.year)
    if not paths.annual.is_file():
        raise FileNotFoundError(paths.annual)
    with open_dataset(paths.annual) as source:
        fraction = source["mcs_precipitation_fraction"].load()

    cyclic, cyclic_lon = add_cyclic_point(fraction.values, coord=fraction.lon.values)
    projection = ccrs.PlateCarree(central_longitude=180)
    fig, axis = plt.subplots(
        figsize=(15, 4.6), subplot_kw={"projection": projection}, constrained_layout=True
    )
    levels = np.arange(0.0, 100.1, 5.0)
    filled = axis.contourf(
        cyclic_lon,
        fraction.lat.values,
        cyclic,
        levels=levels,
        cmap="YlGnBu",
        extend="neither",
        transform=ccrs.PlateCarree(),
    )
    axis.add_feature(cfeature.LAND, facecolor="0.9", zorder=2)
    axis.coastlines(resolution="110m", color="0.25", linewidth=0.6, zorder=3)
    axis.set_extent([-180, 180, args.lat_min, args.lat_max], crs=ccrs.PlateCarree())
    axis.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
    axis.set_yticks(np.arange(np.ceil(args.lat_min / 5) * 5, args.lat_max + 1, 5), crs=ccrs.PlateCarree())
    axis.xaxis.set_major_formatter(LongitudeFormatter(dateline_direction_label=True))
    axis.yaxis.set_major_formatter(LatitudeFormatter())
    axis.gridlines(linewidth=0.4, color="0.4", alpha=0.35, linestyle="--")
    axis.set_title(
        f"{args.year} MCS-associated precipitation fraction ({args.experiment})",
        fontsize=13,
    )
    colorbar = fig.colorbar(
        filled, ax=axis, orientation="horizontal", pad=0.12, shrink=0.78, aspect=40
    )
    colorbar.set_label("MCS-associated precipitation / total precipitation (%)")

    paths.figure_png.parent.mkdir(parents=True, exist_ok=True)
    png_tmp = paths.figure_png.with_name(f".{paths.figure_png.name}.{os.getpid()}.tmp")
    pdf_tmp = paths.figure_pdf.with_name(f".{paths.figure_pdf.name}.{os.getpid()}.tmp")
    fig.savefig(png_tmp, format="png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(pdf_tmp, format="pdf", bbox_inches="tight")
    plt.close(fig)
    png_tmp.replace(paths.figure_png)
    pdf_tmp.replace(paths.figure_pdf)
    print(f"saved figure: {paths.figure_png}")
    print(f"saved figure: {paths.figure_pdf}")


def command_all(args: argparse.Namespace) -> None:
    command_compute(args)
    command_finalize(args)
    command_plot(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "compute", "finalize", "plot", "all"])
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--experiment", default="cntl")
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--lat-min", type=float, default=-15.0)
    parser.add_argument("--lat-max", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--time-chunk", type=int, default=6)
    parser.add_argument("--months", type=int, nargs="+", choices=range(1, 13))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.project = args.project.resolve()
    args.experiment = args.experiment.lower()
    if args.lat_min >= args.lat_max:
        raise ValueError("--lat-min must be smaller than --lat-max")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if not 1 <= args.time_chunk <= 72:
        raise ValueError("--time-chunk must lie between 1 and 72")
    {
        "plan": command_plan,
        "compute": command_compute,
        "finalize": command_finalize,
        "plot": command_plot,
        "all": command_all,
    }[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
