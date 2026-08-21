#!/usr/bin/env python3
"""Extract precipitation inside TOOCAN MCS masks with bounded memory."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class Config:
    experiment: str
    year: int
    lat_min: float
    lat_max: float
    project: Path
    toocan: Path
    overwrite: bool

    @property
    def mask_dir(self) -> Path:
        return (
            self.toocan
            / "outputs/C5_masks_nonoverlap"
            / self.experiment
            / str(self.year)
        )

    @property
    def pr_dir(self) -> Path:
        return (
            self.project
            / "data/mcs_input"
            / self.experiment
            / "PT20M_R02B08_hpz8_CDO"
            / str(self.year)
        )

    @property
    def out_dir(self) -> Path:
        return self.project / "data/mcs_pr" / self.experiment / str(self.year)

    @property
    def region(self) -> str:
        return (
            f"{abs(self.lat_min):g}s{abs(self.lat_max):g}n".replace(".", "p")
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save TOOCAN MCS identifiers and their corresponding precipitation."
    )
    parser.add_argument("--experiment", default="cntl")
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--lat-min", type=float, default=-15.0)
    parser.add_argument("--lat-max", type=float, default=15.0)
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("/work/mh1498/m301257/code_extreme_event"),
    )
    parser.add_argument(
        "--toocan",
        type=Path,
        default=Path("/work/mh1498/m301257/toocan/toocan-python"),
    )
    return parser.parse_args()


def day_paths(config: Config, day: pd.Timestamp) -> tuple[Path, Path, Path]:
    stamp = day.strftime("%Y%m%d")
    mask_file = (
        config.mask_dir
        / day.strftime("%Y_%m_%d")
        / f"ToocanCloudMask_{stamp}.nc"
    )
    pr_file = (
        config.pr_dir
        / day.strftime("%m")
        / (
            f"{config.experiment}_PT20M_R02B08_hpz8_CDO_"
            f"pr_rlut_0p1deg_30S_30N_{stamp}.nc"
        )
    )
    out_file = (
        config.out_dir
        / f"{config.experiment}_mcs_pr_{stamp}_{config.region}.nc"
    )
    return mask_file, pr_file, out_file


def output_is_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path, decode_times=False) as dataset:
            return (
                {"mcs_id", "mcs_pr"}.issubset(dataset.data_vars)
                and dataset.sizes.get("time") == 72
            )
    except Exception:
        return False


def check_grid(config: Config, day: pd.Timestamp) -> None:
    mask_file, pr_file, _ = day_paths(config, day)
    if not mask_file.is_file():
        raise FileNotFoundError(mask_file)
    if not pr_file.is_file():
        raise FileNotFoundError(pr_file)

    with xr.open_dataset(mask_file) as mask_ds, xr.open_dataset(
        pr_file, drop_variables=["rlut"]
    ) as pr_ds:
        mask_lat = mask_ds["latitude"].isel(x=0).values
        mask_lon = mask_ds["longitude"].isel(y=0).values
        if not np.array_equal(mask_ds.time.values, pr_ds.time.values):
            raise ValueError("TOOCAN mask and precipitation times differ")
        if not np.allclose(mask_lat, pr_ds.lat.values):
            raise ValueError("TOOCAN mask and precipitation latitudes differ")
        if not np.allclose(mask_lon, pr_ds.lon.values):
            raise ValueError("TOOCAN mask and precipitation longitudes differ")


def _process_day_once(config: Config, day_text: str) -> dict[str, object]:
    """Process one date. This function runs inside one worker process."""

    day = pd.Timestamp(day_text)
    mask_file, pr_file, out_file = day_paths(config, day)

    if output_is_valid(out_file) and not config.overwrite:
        return {"date": day_text, "status": "skipped", "size_mb": 0.0}
    if not mask_file.is_file() or not pr_file.is_file():
        return {"date": day_text, "status": "missing", "size_mb": 0.0}

    # A process-specific name avoids collisions with stale or briefly cached
    # metadata entries from an earlier compute-node attempt.
    tmp_file = out_file.with_name(
        f".{out_file.stem}.{os.getpid()}.tmp.nc"
    )
    if tmp_file.exists():
        tmp_file.unlink()

    # Each process computes one Dask chunk at a time. Parallelism is supplied by
    # ProcessPoolExecutor, so nested Dask threads would only increase contention.
    with dask.config.set(scheduler="synchronous"):
        with xr.open_dataset(
            mask_file, chunks={}, mask_and_scale=False
        ) as mask_ds, xr.open_dataset(
            pr_file, chunks={}, drop_variables=["rlut"]
        ) as pr_ds:
            if not np.array_equal(mask_ds.time.values, pr_ds.time.values):
                raise ValueError(f"time mismatch: {day_text}")

            lat_slice = slice(config.lat_min - 1e-6, config.lat_max + 1e-6)
            pr = pr_ds["pr"].sel(lat=lat_slice).astype("float32")
            mask = (
                mask_ds["DCS_number"]
                .reset_coords(["latitude", "longitude"], drop=True)
                .rename({"y": "lat", "x": "lon"})
                .assign_coords(lat=pr_ds.lat, lon=pr_ds.lon)
                .sel(lat=lat_slice)
            )

            mcs_id = (
                xr.where(mask > 0, mask, 0).astype("int32").rename("mcs_id")
            )
            mcs_pr = pr.where(mcs_id > 0).rename("mcs_pr")
            mcs_id.attrs = {
                "long_name": "toocan mcs identifier",
                "background_value": 0,
            }
            mcs_pr.attrs = dict(pr_ds["pr"].attrs)
            mcs_pr.attrs["long_name"] = (
                "precipitation within toocan mcs mask"
            )

            result = xr.Dataset({"mcs_id": mcs_id, "mcs_pr": mcs_pr})
            result.attrs = {
                "title": "TOOCAN MCS-masked precipitation",
                "experiment": config.experiment,
                "source_mask": mask_file.name,
                "source_precipitation": pr_file.name,
            }

            chunksizes = (
                1,
                min(151, result.sizes["lat"]),
                min(900, result.sizes["lon"]),
            )
            encoding = {
                "mcs_id": {
                    "dtype": "int32",
                    "_FillValue": None,
                    "zlib": True,
                    "complevel": 4,
                    "shuffle": True,
                    "chunksizes": chunksizes,
                },
                "mcs_pr": {
                    "dtype": "float32",
                    "_FillValue": np.float32(np.nan),
                    "zlib": True,
                    "complevel": 4,
                    "shuffle": True,
                    "chunksizes": chunksizes,
                },
            }
            result.to_netcdf(tmp_file, engine="netcdf4", encoding=encoding)

    tmp_file.replace(out_file)
    return {
        "date": day_text,
        "status": "written",
        "size_mb": round(out_file.stat().st_size / 1e6, 1),
    }


def process_day(config: Config, day_text: str) -> dict[str, object]:
    """Process one date, retrying transient shared-filesystem denials."""

    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            return _process_day_once(config, day_text)
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError("unreachable")


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.lat_min >= args.lat_max:
        raise ValueError("--lat-min must be smaller than --lat-max")

    config = Config(
        experiment=args.experiment.lower(),
        year=args.year,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        project=args.project.resolve(),
        toocan=args.toocan.resolve(),
        overwrite=args.overwrite,
    )
    start = pd.Timestamp(args.start_date or f"{args.year}-01-01")
    end = pd.Timestamp(args.end_date or f"{args.year}-12-31")
    if start.year != args.year or end.year != args.year or end < start:
        raise ValueError("date range must be ordered and contained in --year")

    dates = pd.date_range(start, end, freq="D")
    date_texts = [day.strftime("%Y-%m-%d") for day in dates]
    config.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"experiment : {config.experiment}", flush=True)
    print(f"dates      : {date_texts[0]} .. {date_texts[-1]}", flush=True)
    print(f"latitude   : {config.lat_min:g} .. {config.lat_max:g}", flush=True)
    print(f"workers    : {args.workers}", flush=True)
    print(f"output     : {config.out_dir}", flush=True)
    check_grid(config, dates[0])
    print("grid check : passed", flush=True)

    missing_inputs = sum(
        not mask_file.is_file() or not pr_file.is_file()
        for day in dates
        for mask_file, pr_file, _ in [day_paths(config, day)]
    )
    print(f"input days : {len(dates) - missing_inputs}/{len(dates)} available", flush=True)
    if args.dry_run:
        print("dry run complete; no output was written", flush=True)
        return 0 if missing_inputs == 0 else 1

    started = time.monotonic()
    counts: Counter[str] = Counter()
    errors: list[tuple[str, str]] = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
    ) as executor:
        futures = {
            executor.submit(process_day, config, day_text): day_text
            for day_text in date_texts
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            day_text = futures[future]
            try:
                result = future.result()
                counts[str(result["status"])] += 1
            except Exception as exc:
                counts["error"] += 1
                errors.append((day_text, repr(exc)))

            if completed % 10 == 0 or completed == len(futures):
                elapsed = time.monotonic() - started
                print(
                    f"progress   : {completed}/{len(futures)} "
                    f"written={counts['written']} skipped={counts['skipped']} "
                    f"missing={counts['missing']} error={counts['error']} "
                    f"elapsed={elapsed / 60:.1f} min",
                    flush=True,
                )

    print(f"summary    : {dict(counts)}", flush=True)
    if errors:
        for day_text, message in errors:
            print(f"error      : {day_text}: {message}", flush=True)
    return 1 if counts["missing"] or counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
