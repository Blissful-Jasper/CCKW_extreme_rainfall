#!/usr/bin/env python3
"""Compute and plot 1980 precipitation, extreme-rainfall, and MCS diagnostics.

The workflow is restart-safe and split into five commands::

    python analyze_precip_extreme_mcs_spatial.py plan --year 1980
    python analyze_precip_extreme_mcs_spatial.py compute --year 1980 --workers 12
    python analyze_precip_extreme_mcs_spatial.py finalize --year 1980
    python analyze_precip_extreme_mcs_spatial.py plot --year 1980
    python analyze_precip_extreme_mcs_spatial.py all --year 1980 --workers 12

Full-year precipitation/extreme diagnostics use every precipitation time. MCS
diagnostics use only times present in the daily MCS masks. Monthly partials
store additive sums/counts, so interrupted jobs can resume without averaging
monthly percentages.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import calendar
import contextlib
import gc
import hashlib
import importlib.util
import multiprocessing
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import dask
import numpy as np
import pyarrow.parquet as pq
import xarray as xr

warnings.filterwarnings(
    "ignore",
    message="The return type of `Dataset.dims`",
    category=FutureWarning,
    module="intake_xarray",
)


analysis_version = "2"
catalog_url = "https://data.nextgems-h2020.eu/catalog.yaml"
wet_threshold_mm_day = 0.1
extreme_quantile = 0.99
steps_per_day = 72


@dataclass(frozen=True)
class AnalysisPaths:
    project: Path
    data: Path
    events: Path
    masks: Path
    blocks: Path
    threshold_native: Path
    threshold_regular: Path
    reference_statistics: Path
    partials: Path
    annual: Path
    figure_png: Path
    figure_pdf: Path


def analysis_paths(project: Path, year: int) -> AnalysisPaths:
    data = project / "data" / "extreme_pre_20min"
    figures = project / "figures"
    return AnalysisPaths(
        project=project,
        data=data,
        events=data / f"pr_extreme_{year}_parquet",
        masks=(
            project
            / "data"
            / "MCSs_tracking_Moaap"
            / "cntl_by_year"
            / str(year)
            / "masks"
            / str(year)
        ),
        blocks=data / f"pr_extreme_{year}_mcs_0p1deg_blocks_valid_time",
        threshold_native=data / f"pr_p99_wet_{year}_healpix_z8.nc",
        threshold_regular=data / f"pr_p99_wet_{year}_regular_0p1deg.nc",
        reference_statistics=data / f"pr_extreme_{year}_mcs_nonmcs_spatial_statistics.nc",
        partials=data / f"pr_extreme_mcs_spatial_{year}_monthly",
        annual=data / f"pr_extreme_mcs_spatial_{year}.nc",
        figure_png=figures / f"precip_extreme_mcs_{year}_3x2.png",
        figure_pdf=figures / f"precip_extreme_mcs_{year}_3x2.pdf",
    )


@contextlib.contextmanager
def quiet_file_probe():
    """Hide the site's repeated missing-getfattr message while opening NetCDF."""
    saved_stderr = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)


def open_dataset(path: Path, **kwargs) -> xr.Dataset:
    with quiet_file_probe():
        return xr.open_dataset(path, **kwargs)


def month_dates(year: int, month: int) -> list[date]:
    count = calendar.monthrange(year, month)[1]
    return [date(year, month, day) for day in range(1, count + 1)]


def day_interval(day: date) -> tuple[int, int]:
    start = (day - date(day.year, 1, 1)).days * steps_per_day
    return start, start + steps_per_day


def parse_interval(path: Path) -> tuple[int, int]:
    start, stop = path.stem.removeprefix("part-").split("-")
    return int(start), int(stop)


def selected_block_map(paths: AnalysisPaths) -> dict[int, Path]:
    by_start: dict[int, list[Path]] = {}
    for path in paths.blocks.glob("part-*.nc"):
        start, _ = parse_interval(path)
        by_start.setdefault(start, []).append(path)
    selected: dict[int, Path] = {}
    covered_until = -1
    for start in sorted(by_start):
        path = max(by_start[start], key=lambda item: parse_interval(item)[1])
        _, stop = parse_interval(path)
        if start >= covered_until:
            selected[start] = path
            covered_until = stop
    return selected


def input_files(paths: AnalysisPaths, year: int, month: int) -> list[Path]:
    blocks = selected_block_map(paths)
    files = [paths.threshold_native, paths.threshold_regular]
    for day in month_dates(year, month):
        start, stop = day_interval(day)
        files.extend(
            [
                paths.events / f"part-{start:05d}-{stop:05d}.parquet",
                paths.masks / f"mcs_mask_{day:%Y%m%d}.nc",
                blocks.get(start, paths.blocks / "missing"),
            ]
        )
    return files


def input_fingerprint(paths: AnalysisPaths, year: int, month: int) -> str:
    digest = hashlib.sha256()
    for path in input_files(paths, year, month):
        if not path.exists():
            raise FileNotFoundError(path)
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def validate_thresholds(paths: AnalysisPaths, year: int) -> None:
    for path in (paths.threshold_native, paths.threshold_regular):
        if not path.exists():
            raise FileNotFoundError(path)
        with open_dataset(path) as dataset:
            if int(dataset.attrs.get("year", -1)) != year:
                raise ValueError(f"threshold year mismatch: {path}")
            if not np.isclose(
                float(dataset.attrs.get("wet_threshold_mm_day", np.nan)),
                wet_threshold_mm_day,
            ):
                raise ValueError(f"wet threshold is not {wet_threshold_mm_day}: {path}")
            if not np.isclose(
                float(dataset.attrs.get("extreme_quantile", np.nan)),
                extreme_quantile,
            ):
                raise ValueError(f"extreme quantile is not {extreme_quantile}: {path}")
            if "precipitation_p99" not in dataset:
                raise ValueError(f"missing precipitation_p99: {path}")


def expected_full_steps(year: int) -> int:
    return (366 if calendar.isleap(year) else 365) * steps_per_day


def inspect_local_inputs(paths: AnalysisPaths, year: int) -> dict[str, int]:
    validate_thresholds(paths, year)
    event_files = sorted(paths.events.glob("part-*.parquet"))
    mask_files = sorted(paths.masks.glob("mcs_mask_*.nc"))
    blocks = selected_block_map(paths)
    expected_days = 366 if calendar.isleap(year) else 365
    if len(event_files) != expected_days:
        raise ValueError(f"expected {expected_days} event files, found {len(event_files)}")
    if len(mask_files) != expected_days:
        raise ValueError(f"expected {expected_days} MCS masks, found {len(mask_files)}")
    if len(blocks) != expected_days:
        raise ValueError(f"expected {expected_days} non-overlapping blocks, found {len(blocks)}")

    event_steps = sum(parse_interval(path)[1] - parse_interval(path)[0] for path in event_files)
    mcs_steps = 0
    block_steps = 0
    for mask in mask_files:
        with open_dataset(mask, decode_times=False) as dataset:
            mcs_steps += dataset.sizes["time"]
    for block in blocks.values():
        with open_dataset(block, decode_times=False) as dataset:
            block_steps += dataset.sizes["time"]
    if block_steps != mcs_steps:
        raise ValueError(f"MCS mask/block time mismatch: {mcs_steps} != {block_steps}")
    return {
        "event_files": len(event_files),
        "mask_files": len(mask_files),
        "block_files": len(blocks),
        "event_steps": event_steps,
        "mcs_steps": mcs_steps,
    }


def open_raw_precipitation(year: int) -> xr.DataArray:
    import intake

    with quiet_file_probe():
        catalog = intake.open_catalog(catalog_url)
        precipitation = (
            catalog.ICON.C5.AMIP_CNTL(grid="R02B08", time="PT20M", zoom=8)
            .to_dask()["pr"]
            .sel(time=slice(str(year), str(year)))
            .transpose("time", "cell")
            .astype("float32")
            * np.float32(86400.0)
        ).rename("pr_mm_day")
    precipitation.attrs["units"] = "mm day-1"
    return precipitation


def validate_raw_layout(precipitation: xr.DataArray, year: int) -> None:
    full_steps = expected_full_steps(year)
    if precipitation.sizes["time"] != full_steps:
        raise ValueError(
            f"expected {full_steps} precipitation times, found {precipitation.sizes['time']}"
        )
    times = precipitation["time"].values.astype("datetime64[ns]")
    if len(np.unique(times)) != len(times):
        raise ValueError("raw precipitation contains duplicate times")


def partial_path(paths: AnalysisPaths, year: int, month: int) -> Path:
    return paths.partials / f"partial_{year}{month:02d}.nc"


def partial_is_compatible(path: Path, year: int, month: int, fingerprint: str) -> bool:
    if not path.exists():
        return False
    try:
        with open_dataset(path, decode_times=False) as dataset:
            return (
                str(dataset.attrs.get("analysis_version", "")) == analysis_version
                and int(dataset.attrs.get("year", -1)) == year
                and int(dataset.attrs.get("month", -1)) == month
                and dataset.attrs.get("input_fingerprint", "") == fingerprint
                and np.isclose(
                    float(dataset.attrs.get("wet_threshold_mm_day", np.nan)),
                    wet_threshold_mm_day,
                )
                and np.isclose(
                    float(dataset.attrs.get("extreme_quantile", np.nan)),
                    extreme_quantile,
                )
            )
    except (OSError, ValueError, KeyError):
        return False


def atomic_netcdf(dataset: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique names avoid collisions with stale/inaccessible metadata entries on
    # the shared filesystem and with another process writing nearby outputs.
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    encoding = {}
    for name, variable in dataset.data_vars.items():
        item = {"zlib": True, "complevel": 4, "shuffle": True}
        if variable.ndim == 2:
            item["chunksizes"] = (
                min(201, variable.sizes["lat"]),
                min(600, variable.sizes["lon"]),
            )
        encoding[name] = item
    try:
        dataset.to_netcdf(temporary, encoding=encoding)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def regular_grid(paths: AnalysisPaths) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open_dataset(paths.threshold_regular) as dataset:
        lat = dataset["lat"].values.astype("float32")
        lon = dataset["lon"].values.astype("float32")
        grid_cells = dataset["healpix_cell"].values.astype("int64")
    return lat, lon, grid_cells


def threshold_by_cell(paths: AnalysisPaths, cell_count: int) -> np.ndarray:
    result = np.full(cell_count, np.nan, dtype="float32")
    with open_dataset(paths.threshold_native) as dataset:
        cells = dataset["cell"].values.astype("int64")
        result[cells] = dataset["precipitation_p99"].values.astype("float32")
    return result


def add_events(
    event_path: Path,
    unique_cells: np.ndarray,
    threshold: np.ndarray,
    extreme_sum: np.ndarray,
    extreme_count: np.ndarray,
) -> None:
    table = pq.read_table(event_path, columns=["cell", "pr_mm_day"])
    cells = table["cell"].to_numpy().astype("int64", copy=False)
    values = table["pr_mm_day"].to_numpy().astype("float32", copy=False)
    if cells.size == 0:
        return
    limits = threshold[cells]
    invalid = ~np.isfinite(limits) | ~(values > limits)
    if np.any(invalid):
        raise ValueError(
            f"{event_path.name}: {int(np.count_nonzero(invalid))} events do not satisfy pr > p99"
        )
    local = np.searchsorted(unique_cells, cells)
    if np.any(local >= len(unique_cells)) or np.any(unique_cells[local] != cells):
        raise ValueError(f"{event_path.name}: event cell is absent from the regular-grid mapping")
    np.add.at(extreme_sum, local, values.astype("float64"))
    np.add.at(extreme_count, local, np.uint32(1))


def load_aligned_mask(mask_path: Path, times: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    with open_dataset(mask_path) as dataset:
        mask = dataset["mcs_mask"].sel(time=times).sel(
            lat=lat,
            lon=lon,
            method="nearest",
            tolerance=0.051,
        )
        if mask.sizes["lat"] != len(lat) or mask.sizes["lon"] != len(lon):
            raise ValueError(f"grid shape mismatch: {mask_path}")
        lat_error = float(np.max(np.abs(mask["lat"].values - lat)))
        lon_error = float(np.max(np.abs(mask["lon"].values - lon)))
        if lat_error > 0.051 or lon_error > 0.051:
            raise ValueError(f"grid mismatch: {mask_path}")
        return mask.values > 0


def compute_month_worker(task: dict[str, object]) -> dict[str, object]:
    project = Path(str(task["project"]))
    year = int(task["year"])
    month = int(task["month"])
    time_chunk = int(task["time_chunk"])
    overwrite = bool(task["overwrite"])
    paths = analysis_paths(project, year)
    fingerprint = input_fingerprint(paths, year, month)
    output = partial_path(paths, year, month)
    if not overwrite and partial_is_compatible(output, year, month, fingerprint):
        with open_dataset(output, decode_times=False) as dataset:
            return {
                "month": month,
                "status": "cached",
                "full_steps": int(dataset.attrs["full_time_count"]),
                "mcs_steps": int(dataset.attrs["mcs_time_count"]),
            }

    dask.config.set(scheduler="synchronous")
    precipitation = open_raw_precipitation(year)
    validate_raw_layout(precipitation, year)
    lat, lon, grid_cells = regular_grid(paths)
    unique_cells, grid_inverse = np.unique(grid_cells, return_inverse=True)
    grid_inverse = grid_inverse.reshape(grid_cells.shape)
    threshold = threshold_by_cell(paths, precipitation.sizes["cell"])
    shape = grid_cells.shape

    pr_sum_native = np.zeros(len(unique_cells), dtype="float64")
    pr_count_native = np.zeros(len(unique_cells), dtype="uint32")
    extreme_sum_native = np.zeros(len(unique_cells), dtype="float64")
    extreme_count_native = np.zeros(len(unique_cells), dtype="uint32")
    mcs_valid_pr_sum = np.zeros(shape, dtype="float64")
    mcs_pr_sum = np.zeros(shape, dtype="float64")
    common_extreme_pr_sum = np.zeros(shape, dtype="float64")
    mcs_extreme_pr_sum = np.zeros(shape, dtype="float64")
    mcs_count = np.zeros(shape, dtype="uint32")
    common_extreme_count = np.zeros(shape, dtype="uint32")
    common_mcs_extreme_count = np.zeros(shape, dtype="uint32")
    full_time_count = 0
    mcs_time_count = 0
    blocks = selected_block_map(paths)

    for day in month_dates(year, month):
        start, stop = day_interval(day)
        raw_day = precipitation.isel(
            time=slice(start, stop), cell=unique_cells
        ).compute(scheduler="synchronous")
        raw_values = raw_day.values
        valid_native = np.isfinite(raw_values)
        pr_sum_native += np.where(valid_native, raw_values, 0.0).sum(axis=0, dtype="float64")
        pr_count_native += valid_native.sum(axis=0, dtype="uint32")
        full_time_count += raw_day.sizes["time"]

        event_path = paths.events / f"part-{start:05d}-{stop:05d}.parquet"
        add_events(
            event_path,
            unique_cells,
            threshold,
            extreme_sum_native,
            extreme_count_native,
        )

        block_path = blocks[start]
        mask_path = paths.masks / f"mcs_mask_{day:%Y%m%d}.nc"
        with open_dataset(block_path) as block:
            common_times = block["time"].values.astype("datetime64[ns]")
            raw_times = raw_day["time"].values.astype("datetime64[ns]")
            raw_positions = np.searchsorted(raw_times, common_times)
            if (
                np.any(raw_positions >= len(raw_times))
                or not np.array_equal(raw_times[raw_positions], common_times)
            ):
                raise ValueError(f"raw/block time mismatch: {block_path}")
            mcs = load_aligned_mask(mask_path, common_times, lat, lon)
            mcs_time_count += len(common_times)

            for chunk_start in range(0, len(common_times), time_chunk):
                chunk_stop = min(chunk_start + time_chunk, len(common_times))
                positions = raw_positions[chunk_start:chunk_stop]
                raw_grid = raw_values[positions][:, grid_inverse]
                valid = np.isfinite(raw_grid)
                mcs_chunk = mcs[chunk_start:chunk_stop]
                extreme_pr = block["extreme_pr"].isel(
                    time=slice(chunk_start, chunk_stop)
                ).values
                classification = block["extreme_class"].isel(
                    time=slice(chunk_start, chunk_stop)
                ).values
                extreme = classification > 0
                mcs_extreme = classification == 2
                if np.any(extreme != np.isfinite(extreme_pr)):
                    raise ValueError(f"extreme_pr/classification mismatch: {block_path}")
                if np.any(mcs_extreme != (extreme & mcs_chunk)):
                    raise ValueError(f"MCS classification mismatch: {block_path}")

                mcs_valid_pr_sum += np.where(valid, raw_grid, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_pr_sum += np.where(valid & mcs_chunk, raw_grid, 0.0).sum(
                    axis=0, dtype="float64"
                )
                common_extreme_pr_sum += np.where(extreme, extreme_pr, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_extreme_pr_sum += np.where(mcs_extreme, extreme_pr, 0.0).sum(
                    axis=0, dtype="float64"
                )
                mcs_count += mcs_chunk.sum(axis=0, dtype="uint32")
                common_extreme_count += extreme.sum(axis=0, dtype="uint32")
                common_mcs_extreme_count += mcs_extreme.sum(axis=0, dtype="uint32")
                del raw_grid, valid, extreme_pr, classification, extreme, mcs_extreme
        del raw_day, raw_values, valid_native, mcs
        gc.collect()

    flat_inverse = grid_inverse.ravel()
    dataset = xr.Dataset(
        data_vars={
            "pr_sum": (("lat", "lon"), pr_sum_native[flat_inverse].reshape(shape)),
            "pr_valid_count": (
                ("lat", "lon"),
                pr_count_native[flat_inverse].reshape(shape),
            ),
            "extreme_pr_sum": (
                ("lat", "lon"),
                extreme_sum_native[flat_inverse].reshape(shape),
            ),
            "extreme_count": (
                ("lat", "lon"),
                extreme_count_native[flat_inverse].reshape(shape),
            ),
            "mcs_valid_pr_sum": (("lat", "lon"), mcs_valid_pr_sum),
            "mcs_pr_sum": (("lat", "lon"), mcs_pr_sum),
            "common_extreme_pr_sum": (("lat", "lon"), common_extreme_pr_sum),
            "mcs_extreme_pr_sum": (("lat", "lon"), mcs_extreme_pr_sum),
            "mcs_count": (("lat", "lon"), mcs_count),
            "common_extreme_count": (("lat", "lon"), common_extreme_count),
            "common_mcs_extreme_count": (
                ("lat", "lon"),
                common_mcs_extreme_count,
            ),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "analysis_version": analysis_version,
            "year": year,
            "month": month,
            "full_time_count": full_time_count,
            "mcs_time_count": mcs_time_count,
            "wet_threshold_mm_day": wet_threshold_mm_day,
            "extreme_quantile": extreme_quantile,
            "extreme_relation": "pr > local wet-sample p99",
            "input_fingerprint": fingerprint,
        },
    )
    atomic_netcdf(dataset, output)
    return {
        "month": month,
        "status": "computed",
        "full_steps": full_time_count,
        "mcs_steps": mcs_time_count,
    }


def command_plan(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project_dir, args.year)
    counts = inspect_local_inputs(paths, args.year)
    precipitation = open_raw_precipitation(args.year)
    validate_raw_layout(precipitation, args.year)
    print(
        f"inputs ok: events={counts['event_files']}, masks={counts['mask_files']}, "
        f"blocks={counts['block_files']}"
    )
    print(
        f"times: precipitation={precipitation.sizes['time']}, "
        f"events={counts['event_steps']}, mcs={counts['mcs_steps']}"
    )
    print(
        f"extreme definition: pr > p99 after selecting pr > {wet_threshold_mm_day} mm day-1; "
        f"quantile={extreme_quantile}"
    )


def command_compute(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project_dir, args.year)
    validate_thresholds(paths, args.year)
    months = args.months or list(range(1, 13))
    tasks = [
        {
            "project": str(args.project_dir),
            "year": args.year,
            "month": month,
            "time_chunk": args.time_chunk,
            "overwrite": args.overwrite,
        }
        for month in months
    ]
    workers = max(1, min(args.workers, len(tasks)))
    completed = 0
    if workers == 1:
        for task in tasks:
            result = compute_month_worker(task)
            completed += 1
            print(
                f"months {completed}/{len(tasks)}: {int(result['month']):02d} "
                f"{result['status']}"
            )
        return

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = [executor.submit(compute_month_worker, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            print(
                f"months {completed}/{len(tasks)}: {int(result['month']):02d} "
                f"{result['status']}"
            )


def safe_divide(numerator: xr.DataArray, denominator: xr.DataArray | float) -> xr.DataArray:
    return xr.where(denominator > 0, numerator / denominator, np.nan)


def validate_final_components(components: xr.Dataset, paths: AnalysisPaths) -> None:
    tolerance = 1e-6
    if bool((components["extreme_pr_sum"] > components["pr_sum"] + tolerance).any()):
        raise ValueError("extreme precipitation exceeds total precipitation")
    if bool((components["mcs_extreme_pr_sum"] > components["mcs_pr_sum"] + tolerance).any()):
        raise ValueError("MCS-extreme precipitation exceeds MCS precipitation")
    if bool((components["mcs_pr_sum"] > components["mcs_valid_pr_sum"] + tolerance).any()):
        raise ValueError("MCS precipitation exceeds total precipitation on MCS-valid times")
    if bool(
        (
            components["common_extreme_pr_sum"]
            > components["mcs_valid_pr_sum"] + tolerance
        ).any()
    ):
        raise ValueError("extreme precipitation exceeds total precipitation on common times")
    if bool(
        (
            components["mcs_extreme_pr_sum"]
            > components["common_extreme_pr_sum"] + tolerance
        ).any()
    ):
        raise ValueError("MCS-extreme precipitation exceeds common-time extreme precipitation")
    if bool((components["mcs_extreme_pr_sum"] > components["extreme_pr_sum"] + tolerance).any()):
        raise ValueError("MCS-extreme precipitation exceeds full-year extreme precipitation")

    with open_dataset(paths.reference_statistics) as reference:
        if not np.array_equal(
            components["common_extreme_count"].values,
            reference["total_extreme_count"].values,
        ):
            raise ValueError("common extreme counts differ from reference statistics")
        if not np.array_equal(
            components["common_mcs_extreme_count"].values,
            reference["mcs_extreme_count"].values,
        ):
            raise ValueError("common MCS-extreme counts differ from reference statistics")


def command_finalize(args: argparse.Namespace) -> None:
    paths = analysis_paths(args.project_dir, args.year)
    partials = [partial_path(paths, args.year, month) for month in range(1, 13)]
    missing = [path for path in partials if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing monthly partials: {', '.join(path.name for path in missing)}")

    components: xr.Dataset | None = None
    full_time_count = 0
    mcs_time_count = 0
    for month, path in enumerate(partials, 1):
        fingerprint = input_fingerprint(paths, args.year, month)
        if not partial_is_compatible(path, args.year, month, fingerprint):
            raise ValueError(f"incompatible monthly partial: {path}")
        with open_dataset(path) as monthly:
            loaded = monthly.load()
            full_time_count += int(monthly.attrs["full_time_count"])
            mcs_time_count += int(monthly.attrs["mcs_time_count"])
        components = loaded if components is None else components + loaded
    assert components is not None

    expected_full = expected_full_steps(args.year)
    if full_time_count != expected_full:
        raise ValueError(f"expected {expected_full} full times, found {full_time_count}")
    validate_final_components(components, paths)
    with open_dataset(paths.threshold_regular) as threshold_source:
        precipitation_p99 = threshold_source["precipitation_p99"].load()

    # pr is expressed as mm day-1 at equally spaced 20-minute samples.  Dividing
    # the sum of rates by 72 converts it to accumulated precipitation in mm.
    samples_per_day = float(steps_per_day)

    annual = xr.Dataset(
        data_vars={
            "mean_pr": safe_divide(
                components["pr_sum"], components["pr_valid_count"]
            ),
            "mcs_frequency_pct": components["mcs_count"] / mcs_time_count * 100.0,
            "mean_extreme_pr_contribution": safe_divide(
                components["extreme_pr_sum"], components["pr_valid_count"]
            ),
            "mcs_pr_fraction_pct": safe_divide(
                components["mcs_pr_sum"], components["mcs_valid_pr_sum"]
            )
            * 100.0,
            "extreme_frequency_pct": safe_divide(
                components["extreme_count"], components["pr_valid_count"]
            )
            * 100.0,
            "mcs_extreme_pr_fraction_pct": safe_divide(
                components["mcs_extreme_pr_sum"], components["mcs_valid_pr_sum"]
            )
            * 100.0,
            "precipitation_p99": precipitation_p99,
            "total_precipitation_amount": (
                components["mcs_valid_pr_sum"] / samples_per_day
            ),
            "mcs_precipitation_amount": components["mcs_pr_sum"] / samples_per_day,
            "total_extreme_count": components["common_extreme_count"],
            "mcs_extreme_count": components["common_mcs_extreme_count"],
            "mcs_extreme_occurrence_fraction_pct": safe_divide(
                components["common_mcs_extreme_count"],
                components["common_extreme_count"],
            )
            * 100.0,
            "total_extreme_precipitation_amount": (
                components["common_extreme_pr_sum"] / samples_per_day
            ),
            "mcs_extreme_precipitation_amount": (
                components["mcs_extreme_pr_sum"] / samples_per_day
            ),
            "mcs_fraction_of_extreme_precipitation_pct": safe_divide(
                components["mcs_extreme_pr_sum"],
                components["common_extreme_pr_sum"],
            )
            * 100.0,
        },
        coords={"lat": components["lat"], "lon": components["lon"]},
        attrs={
            "analysis_version": analysis_version,
            "year": args.year,
            "precipitation_time_count": full_time_count,
            "mcs_valid_time_count": mcs_time_count,
            "wet_threshold_mm_day": wet_threshold_mm_day,
            "extreme_quantile": extreme_quantile,
            "extreme_relation": "pr > local wet-sample p99",
            "time_scope": (
                "mean_pr, mean_extreme_pr_contribution, and extreme_frequency_pct use all "
                "precipitation times; all MCS diagnostics and notebook-compatible amount, "
                "count, and fraction fields use only the common MCS-mask-valid times"
            ),
        },
    )
    metadata = {
        "mean_pr": ("Annual-mean precipitation", "mm day-1", "sum(pr) / valid_pr_count"),
        "mcs_frequency_pct": (
            "MCS occurrence frequency",
            "%",
            "100 * sum(mcs_mask > 0) / mcs_valid_time_count",
        ),
        "mean_extreme_pr_contribution": (
            "Annual-mean contribution from extreme precipitation",
            "mm day-1",
            "sum(pr where pr > p99, otherwise 0) / valid_pr_count",
        ),
        "mcs_pr_fraction_pct": (
            "MCS-associated precipitation fraction",
            "%",
            "100 * sum(pr where mcs_mask > 0) / sum(pr on MCS-valid times)",
        ),
        "extreme_frequency_pct": (
            "Extreme precipitation occurrence frequency",
            "%",
            "100 * sum(pr > p99) / valid_pr_count",
        ),
        "mcs_extreme_pr_fraction_pct": (
            "MCS-associated extreme precipitation fraction of total precipitation",
            "%",
            "100 * sum(pr where pr > p99 and mcs_mask > 0) / sum(pr on MCS-valid times)",
        ),
        "precipitation_p99": (
            "Local wet-sample 99th-percentile precipitation threshold",
            "mm day-1",
            "quantile(pr, 0.99) after selecting pr > 0.1 mm day-1",
        ),
        "total_precipitation_amount": (
            "Total precipitation amount on MCS-mask-valid times",
            "mm",
            "sum(pr on MCS-valid times) / 72",
        ),
        "mcs_precipitation_amount": (
            "MCS-associated precipitation amount",
            "mm",
            "sum(pr where mcs_mask > 0) / 72",
        ),
        "total_extreme_count": (
            "Extreme precipitation occurrence count on MCS-mask-valid times",
            "1",
            "sum(pr > local wet-sample p99)",
        ),
        "mcs_extreme_count": (
            "MCS-associated extreme precipitation occurrence count",
            "1",
            "sum(pr > local wet-sample p99 and mcs_mask > 0)",
        ),
        "mcs_extreme_occurrence_fraction_pct": (
            "MCS-associated fraction of extreme precipitation occurrences",
            "%",
            "100 * mcs_extreme_count / total_extreme_count",
        ),
        "total_extreme_precipitation_amount": (
            "Total extreme precipitation amount on MCS-mask-valid times",
            "mm",
            "sum(pr where pr > local wet-sample p99) / 72",
        ),
        "mcs_extreme_precipitation_amount": (
            "MCS-associated extreme precipitation amount",
            "mm",
            "sum(pr where pr > local wet-sample p99 and mcs_mask > 0) / 72",
        ),
        "mcs_fraction_of_extreme_precipitation_pct": (
            "MCS-associated fraction of extreme precipitation amount",
            "%",
            "100 * mcs_extreme_precipitation_amount / total_extreme_precipitation_amount",
        ),
    }
    for name, (long_name, units, formula) in metadata.items():
        annual[name].attrs.update(long_name=long_name, units=units, formula=formula)
        values = annual[name].values
        finite = values[np.isfinite(values)]
        if name.endswith("_pct") and finite.size and (
            finite.min() < -1e-8 or finite.max() > 100.0 + 1e-8
        ):
            raise ValueError(f"{name} is outside 0..100%")
    atomic_netcdf(annual, paths.annual)
    print(
        f"saved annual statistics: {paths.annual} "
        f"(precipitation times={full_time_count}, MCS times={mcs_time_count})"
    )


def positive_levels(data: xr.DataArray, count: int = 21) -> np.ndarray:
    values = data.values
    positive = values[np.isfinite(values) & (values > 0)]
    upper = float(np.nanpercentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(upper) or upper <= 0:
        upper = 1.0
    return np.linspace(0.0, upper, count)


def load_map_function(project: Path):
    path = project.parent / "wave_tools" / "Xianpumap.py"
    spec = importlib.util.spec_from_file_location("wave_tools_xianpumap", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.plot_western_pacific_basemap


def command_plot(args: argparse.Namespace) -> None:
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    paths = analysis_paths(args.project_dir, args.year)
    if not paths.annual.exists():
        raise FileNotFoundError(paths.annual)
    plot_map = load_map_function(paths.project)
    with open_dataset(paths.annual) as source:
        data = source.load()
    extent = [0, 360, -20, 20]
    projection = ccrs.PlateCarree(central_longitude=180)
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 12),
        subplot_kw={"projection": projection},
        constrained_layout=True,
    )
    fig.get_layout_engine().set(rect=(0.0, 0.055, 1.0, 1.0))
    panels = [
        (
            "mean_pr",
            "(a) Annual-mean precipitation",
            "YlGnBu",
            positive_levels(data["mean_pr"]),
            "Annual-mean precipitation (mm day$^{-1}$)",
        ),
        (
            "mcs_frequency_pct",
            "(b) MCS occurrence frequency",
            "viridis",
            positive_levels(data["mcs_frequency_pct"]),
            "MCS occurrence frequency (%)",
        ),
        (
            "mean_extreme_pr_contribution",
            "(c) Annual-mean contribution from extreme precipitation",
            "YlOrRd",
            positive_levels(data["mean_extreme_pr_contribution"]),
            "Extreme precipitation contribution (mm day$^{-1}$)",
        ),
        (
            "mcs_pr_fraction_pct",
            "(d) MCS-associated precipitation fraction",
            "RdYlBu_r",
            np.linspace(0, 100, 21),
            "MCS-associated precipitation fraction (%)",
        ),
        (
            "extreme_frequency_pct",
            "(e) Extreme precipitation occurrence frequency",
            "viridis",
            positive_levels(data["extreme_frequency_pct"]),
            "Extreme precipitation occurrence frequency (%)",
        ),
        (
            "mcs_extreme_pr_fraction_pct",
            "(f) MCS-associated extreme precipitation fraction",
            "RdYlBu_r",
            np.linspace(0, 100, 21),
            "MCS-associated extreme precipitation / total precipitation (%)",
        ),
    ]
    for axis, (name, title, cmap, levels, label) in zip(axes.flat, panels):
        plot_map(
            ax=axis,
            extent=extent,
            central_lon=180,
            data=data[name],
            cmap=cmap,
            levels=levels,
            extend="max" if name not in {"mcs_pr_fraction_pct", "mcs_extreme_pr_fraction_pct"} else "neither",
            cbar_label=label,
            aspect=30,
            title=title,
            save=False,
        )
    fig.text(
        0.5,
        0.012,
        (
            f"(a, c, e): {int(data.attrs['precipitation_time_count'])} precipitation times; "
            f"(b, d, f): {int(data.attrs['mcs_valid_time_count'])} MCS-mask-valid times"
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )
    paths.figure_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figure_png, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(paths.figure_pdf, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures: {paths.figure_png}, {paths.figure_pdf}")


def command_all(args: argparse.Namespace) -> None:
    command_compute(args)
    command_finalize(args)
    command_plot(args)


def build_parser() -> argparse.ArgumentParser:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "compute", "finalize", "plot", "all"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--year", type=int, default=1980)
        subparser.add_argument("--project-dir", type=Path, default=project)
        subparser.add_argument("--time-chunk", type=int, default=6)
        subparser.add_argument(
            "--workers",
            type=int,
            default=min(12, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))),
        )
        subparser.add_argument("--months", type=int, nargs="+", choices=range(1, 13))
        subparser.add_argument("--overwrite", action="store_true")
        subparser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.project_dir = args.project_dir.resolve()
    if args.time_chunk < 1:
        raise ValueError("--time-chunk must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    commands = {
        "plan": command_plan,
        "compute": command_compute,
        "finalize": command_finalize,
        "plot": command_plot,
        "all": command_all,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
