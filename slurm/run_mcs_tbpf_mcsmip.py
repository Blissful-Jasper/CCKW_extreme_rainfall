#!/usr/bin/env python3
"""Run PyFLEXTRKR MCS tracking on ICON C5 nextGEMS HEALPix PT20M data."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import dask
import numpy as np
import pandas as pd
import xarray as xr
from dask.distributed import Client, LocalCluster

from pyflextrkr.ft_utilities import (
    convert_to_cftime,
    get_basetime_from_string,
    load_config,
    setup_logging,
)
from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.identifymcs import identifymcs_tb
from pyflextrkr.idfeature_driver import idfeature_driver
from pyflextrkr.mapfeature_driver import mapfeature_driver
from pyflextrkr.matchtbpf_driver import match_tbpf_tracks
from pyflextrkr.movement_speed import movement_speed
from pyflextrkr.remap_healpix_zarr import remap_to_healpix_zarr
from pyflextrkr.robustmcspf_saag import define_robust_mcs_pf
from pyflextrkr.tracksingle_driver import tracksingle_driver
from pyflextrkr.trackstats_driver import trackstats_driver


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ICON C5 HEALPix8 PT20M MCS tracking workflow."
    )
    parser.add_argument("config_file", help="PyFLEXTRKR YAML configuration file.")
    parser.add_argument(
        "scheduler_file",
        nargs="?",
        help="Dask scheduler JSON file. Required when run_parallel=2.",
    )
    parser.add_argument(
        "--experiment-key",
        default="cntl",
        choices=("cntl", "p4k", "4co2"),
        help="Experiment mapping key from the YAML experiments block.",
    )
    parser.add_argument(
        "--startdate",
        help="Optional override in yyyymmdd.HHMM format, e.g. 19800101.0000.",
    )
    parser.add_argument(
        "--enddate",
        help="Optional override in yyyymmdd.HHMM format, e.g. 19800101.0040.",
    )
    parser.add_argument(
        "--dry-run-catalog",
        action="store_true",
        help="Open and subset the catalog, create the grid file, then exit.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "idfeature", "downstream"),
        default="all",
        help=(
            "Workflow stage to run. 'idfeature' is restart-safe and writes "
            "completion markers; 'downstream' requires completed identification."
        ),
    )
    return parser.parse_args()


def refresh_config_paths(config: dict[str, Any]) -> None:
    """Recompute PyFLEXTRKR output paths after experiment/date overrides."""

    root_path = str(config["root_path"]).rstrip("/")
    startdate = config["startdate"]
    enddate = config["enddate"]

    tracking_outpath = f"{root_path}/{config['tracking_path_name']}/"
    stats_outpath = f"{root_path}/{config['stats_path_name']}/"
    pixeltracking_outpath = (
        f"{root_path}/{config['pixel_path_name']}/{startdate}_{enddate}/"
    )

    os.makedirs(tracking_outpath, exist_ok=True)
    os.makedirs(stats_outpath, exist_ok=True)
    os.makedirs(pixeltracking_outpath, exist_ok=True)

    config.update(
        {
            "root_path": root_path,
            "tracking_outpath": tracking_outpath,
            "stats_outpath": stats_outpath,
            "pixeltracking_outpath": pixeltracking_outpath,
            "cloudid_filebase": "cloudid_",
            "singletrack_filebase": "track_",
            "tracknumbers_filebase": "tracknumbers_",
            "trackstats_filebase": "trackstats_",
            "trackstats_sparse_filebase": "trackstats_sparse_",
            "start_basetime": get_basetime_from_string(startdate),
            "end_basetime": get_basetime_from_string(enddate),
        }
    )


def apply_experiment_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    experiments = config.get("experiments", {})
    if args.experiment_key not in experiments:
        valid = ", ".join(sorted(experiments)) or "<none>"
        raise KeyError(f"Unknown experiment key '{args.experiment_key}'. Valid: {valid}")

    experiment = experiments[args.experiment_key]
    config["experiment_key"] = args.experiment_key
    config["experiment_label"] = experiment.get("label", args.experiment_key.upper())
    config["catalog_source"] = experiment["catalog_source"]
    config["root_path"] = experiment.get(
        "root_path",
        f"{str(config['root_path_base']).rstrip('/')}/{args.experiment_key}",
    )

    if args.startdate:
        config["startdate"] = args.startdate
    if args.enddate:
        config["enddate"] = args.enddate

    refresh_config_paths(config)


def target_values(start: float, stop: float, step: float) -> np.ndarray:
    count = int(round((stop - start) / step))
    return np.round(start + step * np.arange(count + 1, dtype=float), 10)


def ensure_landmask(config: dict[str, Any]) -> None:
    """Create the local 30S-30N target grid/landmask file if it is missing."""

    landmask_path = Path(config["landmask_filename"])
    if landmask_path.exists():
        return

    lat_min, lon_min, lat_max, lon_max = config["geolimits"]
    step = float(config.get("target_grid_step", 0.1))
    lat = target_values(float(lat_min), float(lat_max), step)
    lon = target_values(float(lon_min), float(lon_max), step)

    landmask_path.parent.mkdir(parents=True, exist_ok=True)
    landsea = xr.DataArray(
        np.full((lat.size, lon.size), 100, dtype=np.uint8),
        dims=("lat", "lon"),
        coords={"lat": lat.astype("float32"), "lon": lon.astype("float32")},
        name=config.get("landmask_varname", "landseamask"),
        attrs={
            "long_name": "dummy land-sea mask for PyFLEXTRKR target grid",
            "units": "percent water",
            "note": "Value 100 keeps pf_landfrac at 0 with landfrac_thresh [0, 90].",
        },
    )
    ds = xr.Dataset({landsea.name: landsea})
    ds.to_netcdf(landmask_path)


def catalog_child(catalog: Any, dotted_key: str | None) -> Any:
    """Return a nested intake catalog/source, accepting keys such as ICON.C5."""

    if not dotted_key:
        return catalog
    try:
        return catalog[dotted_key]
    except Exception:
        node = catalog
        for part in dotted_key.split("."):
            node = node[part]
        return node


def normalize_healpix_crs(ds: xr.Dataset, config: dict[str, Any]) -> xr.Dataset:
    """Expose nextGEMS scalar 'healpix' as PyFLEXTRKR's expected 'crs'."""

    if "crs" in ds:
        return ds
    if "healpix" not in ds:
        raise KeyError("Input dataset has neither 'crs' nor 'healpix' grid mapping.")

    crs = ds["healpix"].copy(deep=False)
    crs.name = "crs"
    ds = ds.assign_coords(crs=crs)
    for varname in (config["olr_varname"], config["pcp_varname"]):
        if varname in ds:
            ds[varname].attrs["grid_mapping"] = "crs"
    return ds


def resample_input_dataset(ds: xr.Dataset, config: dict[str, Any]) -> xr.Dataset:
    """Optionally convert PT20M input fields to hourly means before tracking."""

    mode = str(config.get("resample_input", "none")).lower()
    if mode in ("", "none", "false", "0", "cdo_hourly", "precomputed_hourly"):
        return ds

    if mode not in ("hourly", "1h"):
        raise ValueError(f"Unsupported resample_input value: {mode}")

    frequency = str(config.get("resample_frequency", "1h"))
    olr_varname = config["olr_varname"]
    pcp_varname = config["pcp_varname"]

    resampled = ds[[olr_varname, pcp_varname]].resample(time=frequency).mean(
        keep_attrs=True
    )

    for coord_name in ("healpix", "crs", "level_half", "level_full"):
        if coord_name in ds.coords and coord_name not in resampled.coords:
            resampled = resampled.assign_coords({coord_name: ds[coord_name]})
    resampled = normalize_healpix_crs(resampled, config)
    resampled.attrs.update(ds.attrs)
    resampled.attrs["resample_input"] = f"mean over {frequency}"
    return resampled


def hourly_cache_files(config: dict[str, Any]) -> list[Path]:
    years = config.get("hourly_cache_years", [1980, 1993])
    if len(years) != 2:
        raise ValueError("hourly_cache_years must be [start_year, end_year]")

    exp_key = config["experiment_key"]
    exp_label = config["experiment_label"]
    cache_base = Path(config["hourly_cache_base"])
    return [
        cache_base
        / exp_key
        / f"LUMI_AMIP_hpz8_{exp_label}_atm_hourly_{year}.nc"
        for year in range(int(years[0]), int(years[1]) + 1)
    ]


def open_hourly_cache_dataset(config: dict[str, Any]) -> xr.Dataset:
    files = hourly_cache_files(config)
    missing = [path for path in files if not path.exists()]
    if missing:
        preview = "\n".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            "Missing hourly CDO cache files. Run healpix.sh with PREPARE_HOURLY=1 "
            f"or build the cache first. Missing examples:\n{preview}"
        )

    keep_vars = [config["olr_varname"], config["pcp_varname"]]
    chunks = {
        "time": 24,
        "cell": int(config.get("hourly_cache_cell_chunk", 65536)),
    }
    ds = xr.open_mfdataset(
        [str(path) for path in files],
        combine="by_coords",
        chunks=chunks,
        parallel=True,
    )
    missing_vars = [name for name in keep_vars if name not in ds]
    if missing_vars:
        raise KeyError(f"Missing required cache variable(s): {missing_vars}")

    ds = normalize_healpix_crs(ds, config)
    drop_vars = [name for name in ds.data_vars if name not in keep_vars]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    start_datetime = pd.to_datetime(config["startdate"], format="%Y%m%d.%H%M")
    end_datetime = pd.to_datetime(config["enddate"], format="%Y%m%d.%H%M")
    return ds.sel(time=slice(start_datetime, end_datetime))


def open_nextgems_healpix_dataset(config: dict[str, Any]) -> xr.Dataset:
    if config.get("use_hourly_cache", False):
        return open_hourly_cache_dataset(config)

    import intake

    catalog = intake.open_catalog(config["catalog_file"])
    catalog = catalog_child(catalog, config.get("catalog_location"))
    source = catalog_child(catalog, config["catalog_source"])
    ds = source(**config.get("catalog_params", {})).to_dask()

    keep_vars = [config["olr_varname"], config["pcp_varname"]]
    missing = [name for name in keep_vars if name not in ds]
    if missing:
        raise KeyError(f"Missing required input variable(s): {missing}")

    ds = normalize_healpix_crs(ds, config)
    drop_vars = [name for name in ds.data_vars if name not in keep_vars]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    start_datetime = pd.to_datetime(config["startdate"], format="%Y%m%d.%H%M")
    end_datetime = pd.to_datetime(config["enddate"], format="%Y%m%d.%H%M")
    calendar = ds["time"].dt.calendar
    start_cftime = convert_to_cftime(start_datetime, calendar)
    end_cftime = convert_to_cftime(end_datetime, calendar)
    ds = ds.sel(time=slice(start_cftime, end_cftime))
    return resample_input_dataset(ds, config)


def idfeature_completion_dir(config: dict[str, Any]) -> Path:
    """Return the shared directory holding atomic per-timestep completion markers."""

    return Path(config["tracking_outpath"]) / ".idfeature_complete"


def idfeature_completion_marker(config: dict[str, Any], timestamp: str) -> Path:
    return idfeature_completion_dir(config) / f"{timestamp}.done"


def idfeature_range_marker(config: dict[str, Any]) -> Path:
    start = str(config["startdate"]).replace(".", "_")
    end = str(config["enddate"]).replace(".", "_")
    return idfeature_completion_dir(config) / f"range_{start}_{end}.done"


def write_completion_marker(marker: Path, contents: str) -> None:
    """Atomically publish a completion marker on the shared filesystem."""

    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    temporary.write_text(f"{contents}\n", encoding="utf-8")
    os.replace(temporary, marker)


def cloudid_output_path(config: dict[str, Any], timestamp: str) -> Path:
    return Path(config["tracking_outpath"]) / f"{config['cloudid_filebase']}{timestamp}.nc"


def cloudid_file_is_valid(path: Path, timestamp: str) -> bool:
    """Check the inexpensive NetCDF header invariants needed for safe reuse."""

    if not path.is_file() or path.stat().st_size == 0:
        return False

    try:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as dataset:
            required = {"base_time", "feature_number", "nfeatures"}
            if not required.issubset(dataset.variables):
                return False
            actual = float(np.asarray(dataset["base_time"].values).reshape(-1)[0])
    except Exception:
        return False

    expected = (
        pd.to_datetime(timestamp, format="%Y%m%d_%H%M%S")
        - pd.Timestamp("1970-01-01")
    )
    return bool(np.isclose(actual, expected.total_seconds()))


def run_idfeature_timestep(
    input_data: xr.Dataset,
    config: dict[str, Any],
    timestamp: str,
    id_feature: Any,
) -> str:
    """Process one hour once, writing its marker only after successful return."""

    marker = idfeature_completion_marker(config, timestamp)
    if marker.is_file() and marker.stat().st_size > 0:
        return "skipped-marker"

    output = cloudid_output_path(config, timestamp)
    if cloudid_file_is_valid(output, timestamp):
        write_completion_marker(marker, "existing-cloudid")
        return "skipped-existing"

    # A corrupt output is unsafe for downstream tracking. Remove it before a retry;
    # idclouds_tbpf otherwise only deletes an existing file when clouds are present.
    if output.exists():
        output.unlink()

    id_feature(input_data, config)
    write_completion_marker(marker, "processed")
    return "processed"


def _timestamp_strings(ds: xr.Dataset, config: dict[str, Any]) -> list[str]:
    time_coordname = config.get("time_coordname", "time")
    return [
        str(value)
        for value in ds[time_coordname].dt.strftime("%Y%m%d_%H%M%S").values
    ]


def idfeature_nextgems_healpix(config: dict[str, Any]) -> None:
    """Local HEALPix idfeature driver for nextGEMS catalog compatibility."""

    logger = logging.getLogger(__name__)
    input_format = config.get("input_format", "netcdf").lower()
    if input_format != "zarr":
        idfeature_driver(config)
        write_completion_marker(idfeature_range_marker(config), "completed")
        return

    feature_type = config["feature_type"]
    if "tb_pf" not in feature_type:
        idfeature_driver(config)
        write_completion_marker(idfeature_range_marker(config), "completed")
        return

    from pyflextrkr.idclouds_tbpf import idclouds_tbpf as id_feature

    ds = open_nextgems_healpix_dataset(config)
    nfiles = ds.sizes["time"]
    logger.info(
        "Identifying features for %s/%s from %s to %s (%d input steps, resample=%s)",
        config.get("experiment_key", "unknown"),
        config["catalog_source"],
        str(ds.time.values[0]) if nfiles else "<empty>",
        str(ds.time.values[-1]) if nfiles else "<empty>",
        nfiles,
        config.get("resample_input", "none"),
    )

    if nfiles == 0:
        raise RuntimeError("No input timesteps found for the requested time range.")

    resume = bool(config.get("idfeature_resume", True))
    timestamps = _timestamp_strings(ds, config)
    completion_dir = idfeature_completion_dir(config)
    completion_dir.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[int, str]] = []
    reused_markers = 0
    reused_cloudids = 0
    for ifile, timestamp in enumerate(timestamps):
        marker = idfeature_completion_marker(config, timestamp)
        if resume and marker.is_file() and marker.stat().st_size > 0:
            reused_markers += 1
            continue

        output = cloudid_output_path(config, timestamp)
        if resume and cloudid_file_is_valid(output, timestamp):
            write_completion_marker(marker, "existing-cloudid")
            reused_cloudids += 1
            continue

        pending.append((ifile, timestamp))

    logger.info(
        "Cloud-ID resume scan: total=%d, marker-skips=%d, existing-file-skips=%d, pending=%d",
        nfiles,
        reused_markers,
        reused_cloudids,
        len(pending),
    )

    run_parallel = config.get("run_parallel", 0)
    if run_parallel == 0:
        for ifile, timestamp in pending:
            run_idfeature_timestep(ds.isel(time=ifile), config, timestamp, id_feature)
    elif run_parallel >= 1:
        batch_size = int(config.get("idfeature_batch_size", max(1, len(pending))))
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            stop = start + len(batch)
            logger.info(
                "Submitting %d pending idfeature tasks %d:%d of %d",
                len(batch),
                start,
                stop,
                len(pending),
            )
            tasks = [
                dask.delayed(run_idfeature_timestep)(
                    ds.isel(time=ifile), config, timestamp, id_feature
                )
                for ifile, timestamp in batch
            ]
            results = dask.compute(*tasks)
            processed = sum(result == "processed" for result in results)
            skipped = len(results) - processed
            logger.info(
                "Completed idfeature batch %d:%d: processed=%d, skipped=%d",
                start,
                stop,
                processed,
                skipped,
            )
    else:
        raise ValueError(f"Invalid run_parallel value: {run_parallel}")

    write_completion_marker(idfeature_range_marker(config), "completed")
    logger.info("Done identifying features from nextGEMS HEALPix data.")


def connect_dask(config: dict[str, Any], scheduler_file: str | None) -> Client | None:
    logger = logging.getLogger(__name__)
    run_parallel = config.get("run_parallel", 0)

    if run_parallel == 1:
        dask.config.set({"temporary-directory": config.get("dask_tmp_dir", "./")})
        cluster = LocalCluster(n_workers=config["nprocesses"], threads_per_worker=1)
        client = Client(cluster)
        client.run(setup_logging)
        return client

    if run_parallel == 2:
        if not scheduler_file:
            raise ValueError("scheduler_file is required when run_parallel=2")
        timeout = config.get("timeout", 600)
        logger.info("Connecting to Dask scheduler at %s with timeout %s", scheduler_file, timeout)
        client = Client(scheduler_file=scheduler_file, timeout=timeout)
        client.run(setup_logging)
        logger.info("Successfully connected to Dask scheduler")
        return client

    logger.info("Running in serial.")
    return None


def run_workflow(config: dict[str, Any], stage: str = "all") -> None:
    if stage not in {"all", "idfeature", "downstream"}:
        raise ValueError(f"Unsupported workflow stage: {stage}")

    trackstats_filebase = config["trackstats_filebase"]
    mcsrobust_filebase = config["mcsrobust_filebase"]

    if stage in {"all", "idfeature"} and config.get("run_idfeature", False):
        idfeature_nextgems_healpix(config)

    if stage == "idfeature":
        return

    if stage == "downstream" and not idfeature_range_marker(config).is_file():
        raise RuntimeError(
            "Downstream tracking requires completed cloud identification for "
            f"{config['startdate']} to {config['enddate']}."
        )

    if config.get("run_tracksingle", False):
        tracksingle_driver(config)

    if config.get("run_gettracks", False):
        gettracknumbers(config)

    if config.get("run_trackstats", False):
        trackstats_driver(config)

    if config.get("run_identifymcs", False):
        identifymcs_tb(config)

    if config.get("run_matchpf", False):
        match_tbpf_tracks(config)

    if config.get("run_robustmcs", False):
        define_robust_mcs_pf(config)

    if config.get("run_mapfeature", False):
        mapfeature_driver(config, trackstats_filebase=mcsrobust_filebase)

    if config.get("run_speed", False):
        movement_speed(config)

    if config.get("run_remap_healpix", False):
        remap_to_healpix_zarr(config)

    logging.getLogger(__name__).info("All-track stats file base: %s", trackstats_filebase)


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    args = parse_args()

    config = load_config(args.config_file)
    apply_experiment_overrides(config, args)
    ensure_landmask(config)

    if args.dry_run_catalog:
        ds = open_nextgems_healpix_dataset(config)
        logger.info("Dry-run catalog open succeeded.")
        logger.info("Experiment: %s", args.experiment_key)
        logger.info("Catalog source: %s", config["catalog_source"])
        logger.info("Sizes: %s", dict(ds.sizes))
        logger.info("Variables: %s", list(ds.data_vars))
        logger.info("Coordinates: %s", list(ds.coords))
        logger.info("Time range: %s to %s", ds.time.values[0], ds.time.values[-1])
        ds.close()
        return

    client = None
    try:
        client = connect_dask(config, args.scheduler_file)
        run_workflow(config, args.stage)
    except Exception:
        logger.exception("MCS tracking workflow failed")
        raise
    finally:
        if client is not None:
            logger.info("Shutting down Dask client...")
            client.close()
            logger.info("Dask client shutdown complete.")


if __name__ == "__main__":
    main()
