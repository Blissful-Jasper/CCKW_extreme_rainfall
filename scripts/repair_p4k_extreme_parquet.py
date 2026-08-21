#!/usr/bin/env python
"""Repair invalid daily P4K extreme-event Parquet partitions."""

from pathlib import Path
import gc
import os
import subprocess
import tempfile
import time
import uuid

import dask
import intake
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr


PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
YEAR = 1980
ZOOM = 8
TIME_BLOCK = 72
EXPERIMENT = "AMIP_P4K"
DATA_DIR = PROJECT / "data/extreme_pre_20min/p4k"
THRESHOLD_PATH = DATA_DIR / f"pr_p99_wet_p4k_{YEAR}_healpix_z{ZOOM}.nc"
EVENT_DIR = DATA_DIR / f"pr_extreme_p4k_{YEAR}_parquet"
REQUIRED_COLUMNS = ["time", "cell", "lon", "lat", "pr_mm_day"]

dask.config.set(scheduler="threads", num_workers=1)


def partition_is_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        metadata = pq.read_metadata(path)
        return metadata.schema.names == REQUIRED_COLUMNS and metadata.num_rows >= 0
    except (OSError, pa.ArrowInvalid):
        return False


def write_parquet_atomic(table: pa.Table, output_file: Path, retries: int = 10) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(os.environ.get("TMPDIR", "/tmp"))
    shared_temporary = None
    try:
        with tempfile.TemporaryDirectory(prefix="p4k-extreme-repair-", dir=scratch_root) as scratch:
            local_file = Path(scratch) / output_file.name
            pq.write_table(table, local_file, compression="zstd", use_dictionary=["cell"])
            local_metadata = pq.read_metadata(local_file)
            if local_metadata.num_rows != table.num_rows:
                raise OSError("local Parquet row count is incomplete")
            local_size = local_file.stat().st_size

            for attempt in range(1, retries + 1):
                shared_temporary = output_file.with_name(
                    f"{output_file.stem}.partial-{os.getpid()}-{uuid.uuid4().hex}.parquet"
                )
                try:
                    subprocess.run(
                        ["/usr/bin/cp", "--", str(local_file), str(shared_temporary)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    if shared_temporary.stat().st_size != local_size:
                        raise OSError("shared Parquet copy has the wrong size")
                    copied_metadata = pq.read_metadata(shared_temporary)
                    if copied_metadata.num_rows != table.num_rows:
                        raise OSError("shared Parquet row count is incomplete")
                    os.replace(shared_temporary, output_file)
                    return
                except (OSError, pa.ArrowInvalid, subprocess.CalledProcessError):
                    shared_temporary.unlink(missing_ok=True)
                    if attempt == retries:
                        raise
                    time.sleep(min(2 * attempt, 10))
    finally:
        if shared_temporary is not None:
            shared_temporary.unlink(missing_ok=True)


def main() -> None:
    expected_steps = (366 if np.datetime64(f"{YEAR}-12-31") - np.datetime64(f"{YEAR}-01-01") == 365 else 365) * 72
    expected_files = [
        EVENT_DIR / f"part-{start:05d}-{min(start + TIME_BLOCK, expected_steps):05d}.parquet"
        for start in range(0, expected_steps, TIME_BLOCK)
    ]
    invalid = [path for path in expected_files if not partition_is_valid(path)]
    print(f"Invalid or missing partitions: {len(invalid)}")
    for path in invalid:
        print(f"  {path.name}")
    if not invalid:
        print("Nothing to repair.")
        return

    with xr.open_dataset(THRESHOLD_PATH) as threshold_ds:
        if threshold_ds.attrs.get("experiment") != EXPERIMENT:
            raise ValueError(f"Wrong experiment in {THRESHOLD_PATH}")
        cells = threshold_ds["cell"].values.astype("int64", copy=True)
        threshold = threshold_ds["precipitation_p99"].values.astype("float32", copy=True)
        cell_lon = threshold_ds["lon"].values.astype("float32", copy=True)
        cell_lat = threshold_ds["lat"].values.astype("float32", copy=True)

    catalog = intake.open_catalog("https://data.nextgems-h2020.eu/catalog.yaml")
    source = catalog.ICON.C5.AMIP_P4K
    precipitation = (
        source(grid="R02B08", time="PT20M", zoom=ZOOM)
        .to_dask()["pr"]
        .sel(time=slice(str(YEAR), str(YEAR)))
        .astype("float32")
        * np.float32(86400.0)
    )

    for output_file in invalid:
        start_text, stop_text = output_file.stem.removeprefix("part-").split("-")
        start, stop = int(start_text), int(stop_text)
        print(f"Recomputing {output_file.name} ({start}:{stop})", flush=True)
        block = precipitation.isel(time=slice(start, stop), cell=cells).compute()
        values = block.values
        time_position, cell_position = np.nonzero(values > threshold[None, :])
        table = pa.table(
            {
                "time": pa.array(block["time"].values[time_position], type=pa.timestamp("ns")),
                "cell": pa.array(cells[cell_position].astype("int32", copy=False)),
                "lon": pa.array(cell_lon[cell_position]),
                "lat": pa.array(cell_lat[cell_position]),
                "pr_mm_day": pa.array(values[time_position, cell_position].astype("float32", copy=False)),
            }
        )
        write_parquet_atomic(table, output_file)
        print(f"Repaired {output_file.name}: {table.num_rows:,} rows", flush=True)
        del block, values, time_position, cell_position, table
        gc.collect()

    remaining = [path for path in expected_files if not partition_is_valid(path)]
    if remaining:
        raise RuntimeError(f"Validation failed for {len(remaining)} partition(s): {remaining}")
    print(f"Validation complete: all {len(expected_files)} partitions are valid.")


if __name__ == "__main__":
    main()
