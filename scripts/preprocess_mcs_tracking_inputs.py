#!/usr/bin/env python3
"""Preprocess ICON C5 high-frequency tropical fields for MCS tracking.

The Feng et al. (2021, JGR Atmospheres, doi:10.1029/2020JD034202)
tracking workflow combines cold cloud-top information from satellite IR
brightness temperature with precipitation features.  ICON C5 does not expose a
direct satellite-equivalent IR Tb field in the standard atmosphere files, so
this script prepares:

* pr: precipitation rate converted from kg m-2 s-1 to mm h-1
* tb: effective brightness temperature derived from rlut using Stefan-Boltzmann

The preferred input is the local R02B08 hpz8 PT20M files under
/work/mh1570/C5/experiments, which are close to the 10 km, sub-hourly data
requirements.  The public intake catalog entry is retained as a daily fallback,
but it is not suitable for MCS lifecycle tracking.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import dask
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar


BASE_DIR = Path("/work/mh1498/m301257")
PROJECT_DIR = BASE_DIR / "code_extreme_event"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data/mcs_tracking_inputs_0p1deg_tropics"
CATALOG_URL = "https://data.nextgems-h2020.eu/catalog.yaml"
C5_ROOT = Path("/work/mh1570/C5/experiments")
SIGMA_SB = 5.670374419e-8

EXPERIMENTS = {
    "cntl": {
        "label": "CNTL",
        "catalog_key": "AMIP_CNTL",
        "path": C5_ROOT / "LUMI_AMIP_R02B08_CNTL" / "public",
    },
    "p4k": {
        "label": "P4K",
        "catalog_key": "AMIP_P4K",
        "path": C5_ROOT / "LUMI_AMIP_R02B08_P4K" / "public",
    },
    "4co2": {
        "label": "4CO2",
        "catalog_key": "AMIP_4CO2",
        "path": C5_ROOT / "LUMI_AMIP_R02B08_4CO2" / "public",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert ICON C5 HEALPix high-frequency tropical fields to a "
            "0.1 degree lat-lon grid for later MCS tracking."
        )
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["cntl"],
        choices=sorted(EXPERIMENTS),
        help="Experiments to process. Default: cntl",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(range(1979, 1994)),
        help="Years to process. Default: 1979-1993, the common CNTL/P4K PT20M period.",
    )
    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        default=None,
        help="Months to process. Default: all months available in each year.",
    )
    parser.add_argument(
        "--products",
        nargs="+",
        default=["pr", "tb"],
        choices=("pr", "rlut", "tb"),
        help="Output products. tb is derived from rlut. Default: pr tb",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "pt20m", "catalog-p1d"),
        default="auto",
        help="Input source. auto prefers local PT20M files and falls back to catalog P1D.",
    )
    parser.add_argument("--catalog-url", default=CATALOG_URL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-lat-min", type=float, default=-30.0)
    parser.add_argument("--target-lat-max", type=float, default=30.0)
    parser.add_argument("--target-lon-min", type=float, default=0.0)
    parser.add_argument("--target-lon-max", type=float, default=359.9)
    parser.add_argument("--target-step", type=float, default=0.1)
    parser.add_argument(
        "--grid-minmax-lat",
        type=float,
        default=32.0,
        help="Latitude half-width used during HEALPix-to-ring conversion.",
    )
    parser.add_argument("--grid-nside", type=int, default=256)
    parser.add_argument("--grid-nest", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--steps-per-file",
        type=int,
        default=72,
        help="Maximum source time steps per output file. 72 = one PT20M day.",
    )
    parser.add_argument(
        "--cell-chunk",
        type=int,
        default=16384,
        help="Dask chunk size along the HEALPix cell dimension.",
    )
    parser.add_argument(
        "--interp-method",
        choices=("linear", "nearest"),
        default="linear",
        help="Interpolation from intermediate lat-lon rings to the 0.1 degree grid.",
    )
    parser.add_argument(
        "--scheduler",
        choices=("threads", "synchronous", "distributed"),
        default="threads",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("DASK_NUM_WORKERS", 8))),
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=int(os.environ.get("DASK_THREADS_PER_WORKER", 1)),
    )
    parser.add_argument(
        "--memory-limit",
        default=os.environ.get("DASK_MEMORY_LIMIT", "auto"),
    )
    parser.add_argument("--dashboard-address", default=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"))
    parser.add_argument("--compression-level", type=int, default=4)
    parser.add_argument("--output-time-chunk", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Stop after this many output windows. Useful for smoke tests.",
    )
    return parser


def ensure_import_paths() -> None:
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))


def target_values(start: float, stop: float, step: float) -> np.ndarray:
    count = int(round((stop - start) / step))
    values = start + step * np.arange(count + 1, dtype=float)
    return np.round(values, 10)


def required_source_variables(products: Iterable[str]) -> list[str]:
    variables: list[str] = []
    if "pr" in products:
        variables.append("pr")
    if "rlut" in products or "tb" in products:
        variables.append("rlut")
    return variables


def pt20m_file(exp_key: str, year: int) -> Path:
    exp = EXPERIMENTS[exp_key]
    label = exp["label"]
    return exp["path"] / f"LUMI_AMIP_hpz8_{label}_atm_PT20M_{year}.nc"


def p1d_catalog_dataset(exp_key: str, source_vars: list[str], args: argparse.Namespace) -> xr.Dataset:
    import intake

    cat = intake.open_catalog(args.catalog_url)
    key = EXPERIMENTS[exp_key]["catalog_key"]
    return cat.ICON.C5[key].to_dask()[source_vars]


def open_source_dataset(exp_key: str, year: int, source_vars: list[str], args: argparse.Namespace) -> tuple[xr.Dataset, str]:
    path = pt20m_file(exp_key, year)
    if args.source in ("auto", "pt20m") and path.exists():
        ds = xr.open_dataset(
            path,
            chunks={"time": min(args.steps_per_file, 72), "cell": args.cell_chunk},
        )[source_vars]
        return ds, "PT20M_R02B08_hpz8"

    if args.source == "pt20m":
        raise FileNotFoundError(f"PT20M file not found: {path}")

    ds = p1d_catalog_dataset(exp_key, source_vars, args).sel(time=str(year))
    return ds, "P1D_catalog_R02B08_hpz8"


def select_month(ds: xr.Dataset, year: int, month: int) -> xr.Dataset:
    mask = (ds.time.dt.year == year) & (ds.time.dt.month == month)
    return ds.sel(time=mask)


def output_file(
    output_root: Path,
    exp_key: str,
    source_label: str,
    date_label: str,
    products: list[str],
    lat_min: float,
    lat_max: float,
) -> Path:
    product_label = "_".join(products)
    region = f"{abs(lat_min):g}{'S' if lat_min < 0 else 'N'}_{abs(lat_max):g}{'N' if lat_max >= 0 else 'S'}"
    return (
        output_root
        / exp_key
        / source_label
        / f"{date_label[:4]}"
        / f"{date_label[:6]}"
        / f"{exp_key}_{source_label}_{product_label}_0p1deg_{region}_{date_label}.nc"
    )


@contextmanager
def dask_runtime(args: argparse.Namespace):
    if args.scheduler != "distributed":
        dask.config.set(scheduler=args.scheduler, num_workers=max(1, args.num_workers))
        print(
            f"Dask scheduler: {args.scheduler}, workers: {max(1, args.num_workers)}",
            flush=True,
        )
        yield None
        return

    try:
        from dask.distributed import Client, LocalCluster
    except ImportError:
        dask.config.set(scheduler="threads", num_workers=max(1, args.num_workers))
        print("dask.distributed unavailable; using threaded scheduler.", flush=True)
        yield None
        return

    cluster = LocalCluster(
        n_workers=max(1, args.num_workers),
        threads_per_worker=max(1, args.threads_per_worker),
        processes=True,
        memory_limit=args.memory_limit,
        dashboard_address=args.dashboard_address,
    )
    client = Client(cluster)
    print(f"Dask dashboard: {client.dashboard_link}", flush=True)
    try:
        yield client
    finally:
        client.close()
        cluster.close()


def convert_dataarray_to_target_grid(
    da: xr.DataArray,
    *,
    grid_dict: dict,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    interp_method: str,
) -> xr.DataArray:
    from wave_tools.utils import dataarray_to_equatorial_latlon_grid

    lonlat = dataarray_to_equatorial_latlon_grid(da, "healpix", grid_dict)
    target = lonlat.interp(lat=target_lat, lon=target_lon, method=interp_method)
    return target.transpose("time", "lat", "lon")


def build_products_for_window(
    window_ds: xr.Dataset,
    products: list[str],
    *,
    grid_dict: dict,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    interp_method: str,
) -> xr.Dataset:
    out_vars: dict[str, xr.DataArray] = {}
    rlut_target: xr.DataArray | None = None

    if "pr" in products:
        pr = convert_dataarray_to_target_grid(
            window_ds["pr"],
            grid_dict=grid_dict,
            target_lat=target_lat,
            target_lon=target_lon,
            interp_method=interp_method,
        )
        pr = (pr * 3600.0).astype("float32")
        pr.name = "pr"
        pr.attrs.update(
            {
                "long_name": "precipitation rate",
                "units": "mm h-1",
                "conversion": "ICON pr kg m-2 s-1 multiplied by 3600",
            }
        )
        out_vars["pr"] = pr

    if "rlut" in products or "tb" in products:
        rlut_target = convert_dataarray_to_target_grid(
            window_ds["rlut"],
            grid_dict=grid_dict,
            target_lat=target_lat,
            target_lon=target_lon,
            interp_method=interp_method,
        ).astype("float32")
        rlut_target.name = "rlut"
        rlut_target.attrs.update(
            {
                "long_name": "toa outgoing longwave radiation",
                "units": "W m-2",
            }
        )

    if "rlut" in products and rlut_target is not None:
        out_vars["rlut"] = rlut_target

    if "tb" in products and rlut_target is not None:
        tb = xr.where(rlut_target > 0.0, (rlut_target / SIGMA_SB) ** 0.25, np.nan).astype("float32")
        tb.name = "tb"
        tb.attrs.update(
            {
                "long_name": "effective brightness temperature derived from rlut",
                "units": "K",
                "derivation": "tb = (rlut / sigma_sb) ** 0.25",
                "note": "Approximate cloud-top proxy; not a satellite IR channel Tb.",
            }
        )
        out_vars["tb"] = tb

    return xr.Dataset(out_vars)


def netcdf_encoding(ds: xr.Dataset, args: argparse.Namespace) -> dict:
    encoding = {}
    for name, da in ds.data_vars.items():
        chunksizes = []
        for dim in da.dims:
            if dim == "time":
                chunksizes.append(min(args.output_time_chunk, da.sizes[dim]))
            elif dim == "lat":
                chunksizes.append(min(64, da.sizes[dim]))
            elif dim == "lon":
                chunksizes.append(min(720, da.sizes[dim]))
            else:
                chunksizes.append(da.sizes[dim])
        encoding[name] = {
            "zlib": True,
            "complevel": args.compression_level,
            "dtype": "float32",
            "chunksizes": tuple(chunksizes),
        }
    return encoding


def date_label_from_times(times: xr.DataArray) -> str:
    first = times.values[0]
    text = np.datetime_as_string(first, unit="m")
    return text.replace("-", "").replace(":", "")[:13]


def iter_time_windows(ds: xr.Dataset, steps_per_file: int):
    ntime = ds.sizes["time"]
    for start in range(0, ntime, steps_per_file):
        stop = min(start + steps_per_file, ntime)
        yield ds.isel(time=slice(start, stop))


def write_window(
    window_ds: xr.Dataset,
    *,
    exp_key: str,
    source_label: str,
    products: list[str],
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    grid_dict: dict,
    args: argparse.Namespace,
) -> Path:
    date_label = date_label_from_times(window_ds.time)
    out_path = output_file(
        args.output_dir,
        exp_key,
        source_label,
        date_label,
        products,
        args.target_lat_min,
        args.target_lat_max,
    )
    if out_path.exists() and not args.overwrite:
        print(f"Skip existing: {out_path}", flush=True)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Processing {exp_key.upper()} {date_label}: "
        f"{window_ds.sizes['time']} steps -> {out_path}",
        flush=True,
    )
    out_ds = build_products_for_window(
        window_ds,
        products,
        grid_dict=grid_dict,
        target_lat=target_lat,
        target_lon=target_lon,
        interp_method=args.interp_method,
    )
    out_ds.attrs.update(
        {
            "preprocessing": "ICON C5 HEALPix to tropical 0.1 degree lat-lon grid",
            "mcs_tracking_reference": "Feng et al. 2021 JGR Atmospheres, doi:10.1029/2020JD034202",
            "source_label": source_label,
            "grid_nside": args.grid_nside,
            "grid_nest": str(args.grid_nest),
            "grid_minmax_lat": args.grid_minmax_lat,
            "target_lat_min": args.target_lat_min,
            "target_lat_max": args.target_lat_max,
            "target_lon_min": args.target_lon_min,
            "target_lon_max": args.target_lon_max,
            "target_step_degrees": args.target_step,
            "interp_method": args.interp_method,
        }
    )
    with ProgressBar():
        out_ds.to_netcdf(out_path, engine="netcdf4", encoding=netcdf_encoding(out_ds, args))
    out_ds.close()
    gc.collect()
    return out_path


def dry_run(args: argparse.Namespace, products: list[str], target_lat: np.ndarray, target_lon: np.ndarray) -> None:
    print("Dry run only; no data will be written.")
    print(f"Products: {products}")
    print(f"Target grid: lat={target_lat.size}, lon={target_lon.size}, step={args.target_step:g} deg")
    print(f"Approx points per time step: {target_lat.size * target_lon.size:,}")
    for exp_key in args.experiments:
        for year in args.years:
            path = pt20m_file(exp_key, year)
            if path.exists():
                print(f"{exp_key.upper()} {year}: PT20M file found: {path}")
            else:
                print(f"{exp_key.upper()} {year}: PT20M file missing; catalog fallback key={EXPERIMENTS[exp_key]['catalog_key']}")


def main(argv: list[str] | None = None) -> None:
    ensure_import_paths()
    args = build_parser().parse_args(argv)
    products = list(dict.fromkeys(args.products))
    source_vars = required_source_variables(products)
    target_lat = target_values(args.target_lat_min, args.target_lat_max, args.target_step)
    target_lon = target_values(args.target_lon_min, args.target_lon_max, args.target_step)
    grid_dict = {
        "nside": args.grid_nside,
        "nest": args.grid_nest,
        "minmax_lat": max(args.grid_minmax_lat, abs(args.target_lat_min), abs(args.target_lat_max)),
    }

    if args.dry_run:
        dry_run(args, products, target_lat, target_lon)
        return

    with dask_runtime(args):
        written_windows = 0
        for exp_key in args.experiments:
            for year in args.years:
                ds, source_label = open_source_dataset(exp_key, year, source_vars, args)
                months = args.months or sorted(int(value) for value in np.unique(ds.time.dt.month.values))
                try:
                    for month in months:
                        month_ds = select_month(ds, year, int(month))
                        if month_ds.sizes.get("time", 0) == 0:
                            print(f"No data for {exp_key.upper()} {year}-{int(month):02d}; skipping.")
                            continue
                        for window_ds in iter_time_windows(month_ds, args.steps_per_file):
                            write_window(
                                window_ds,
                                exp_key=exp_key,
                                source_label=source_label,
                                products=products,
                                target_lat=target_lat,
                                target_lon=target_lon,
                                grid_dict=grid_dict,
                                args=args,
                            )
                            written_windows += 1
                            if args.max_windows is not None and written_windows >= args.max_windows:
                                print(f"Reached --max-windows={args.max_windows}; stopping.")
                                return
                finally:
                    ds.close()

    print("Done.")


if __name__ == "__main__":
    main()
