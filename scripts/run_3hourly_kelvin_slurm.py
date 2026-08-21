#!/usr/bin/env python3
"""Restart-safe SLURM runner for ICON-C5 PT3H remapcon and Kelvin filtering."""
from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PROJECT_ROOT = Path("/work/mh1498/m301257")
sys.path.insert(0, str(PROJECT_ROOT))
from wave_tools.filters import CCKWFilter

CDO = Path("/sw/spack-levante/cdo-2.5.0-2y3oih/bin/cdo")
FILTER_START = pd.Timestamp("1979-12-01T00:00:00")
FILTER_END = pd.Timestamp("1994-01-31T21:00:00")
ANALYSIS_START = pd.Timestamp("1980-01-01T00:00:00")
ANALYSIS_END = pd.Timestamp("1993-12-31T21:00:00")
YEAR1980_START = pd.Timestamp("1980-01-01T00:00:00")
YEAR1980_END = pd.Timestamp("1980-12-31T21:00:00")
VARIABLE = "pr"
SPD = 8


def paths(experiment: str, chunk_days: int) -> dict[str, Path | str]:
    tags = {"cntl": "CNTL", "p4k": "P4K", "4co2": "4CO2"}
    tag = tags[experiment]
    out = PROJECT_ROOT / "code_extreme_event/notebooks/wave_filter/processed_data_3hourly_2p5deg/1980_1993" / f"amip_{experiment}"
    return {
        "tag": tag,
        "raw": Path(f"/work/mh1570/C5/experiments/LUMI_AMIP_R02B08_{tag}/public"),
        "out": out,
        "chunks": out / f"direct_remapcon_{chunk_days}day_197912_199401",
        "grid": out / "grid_2p5deg_20S20N.txt",
        "weights": out / "remapcon_hpz8_to_2p5deg_20S20N_weights.nc",
        "buffered": out / "pr_3hourly_remapcon_2p5deg_20S20N_197912_199401.nc",
        "analysis": out / "pr_3hourly_remapcon_2p5deg_20S20N_1980_1993.nc",
        "kelvin": out / "pr_kelvin_remapcon_2p5deg_20S20N_1980_1993.nc",
        "kelvin1980": out / "pr_kelvin_remapcon_2p5deg_20S20N_1980.nc",
    }


def prepare(p: dict[str, Path | str]) -> None:
    Path(p["out"]).mkdir(parents=True, exist_ok=True)
    Path(p["chunks"]).mkdir(parents=True, exist_ok=True)
    Path(p["grid"]).write_text(
        "gridtype = lonlat\nxsize = 144\nysize = 17\n"
        "xname = lon\nxunits = degrees_east\nxfirst = 0\nxinc = 2.5\n"
        "yname = lat\nyunits = degrees_north\nyfirst = -20\nyinc = 2.5\n"
    )


def raw_file(p: dict[str, Path | str], year: int) -> Path:
    tag = str(p["tag"])
    path = Path(p["raw"]) / f"LUMI_AMIP_hpz8_{tag}_atm_PT3H_{year}.nc"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run(cmd: list[str], output: Path | None = None) -> None:
    print(" ".join(cmd), flush=True)
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode:
        if output:
            output.unlink(missing_ok=True)
        raise RuntimeError(f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    if result.stderr.strip():
        print(result.stderr.strip(), flush=True)


def validate(path: Path, variable: str, count: int, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path) as ds:
            if variable not in ds or ds.sizes.get("time") != count or ds.sizes.get("lat") != 17 or ds.sizes.get("lon") != 144:
                return False
            if pd.Timestamp(ds.time.values[0]) != start or pd.Timestamp(ds.time.values[-1]) != end:
                return False
            np.testing.assert_allclose(ds.lat, np.arange(-20, 20.01, 2.5))
            np.testing.assert_allclose(ds.lon, np.arange(0, 360, 2.5))
        return True
    except Exception:
        return False


def chunk_bounds(days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    result = []
    cursor = FILTER_START
    stop_all = FILTER_END + pd.Timedelta(hours=3)
    while cursor < stop_all:
        next_year = pd.Timestamp(cursor.year + 1, 1, 1)
        stop = min(cursor + pd.Timedelta(days=days), next_year, stop_all)
        result.append((cursor, stop))
        cursor = stop
    return result


def chunk_path(p: dict[str, Path | str], start: pd.Timestamp, stop: pd.Timestamp) -> Path:
    return Path(p["chunks"]) / f"pr_{start:%Y%m%d}_{stop:%Y%m%d}_3hourly_2p5deg.nc"


def weights(p: dict[str, Path | str]) -> None:
    target = Path(p["weights"])
    if target.is_file() and target.stat().st_size > 0:
        print("skip valid weights", flush=True)
        return
    run([str(CDO), "--force", "-L", "-O", "-P", "8", f"gencon,{p['grid']}", "-seltimestep,1", "-selname,pr", str(raw_file(p, 1979)), str(target)], target)


def process_chunk(p: dict[str, Path | str], days: int, index: int) -> None:
    bounds = chunk_bounds(days)
    if index >= len(bounds):
        print(f"index {index} outside 0..{len(bounds)-1}; nothing to do")
        return
    start, stop = bounds[index]
    target = chunk_path(p, start, stop)
    count = len(pd.date_range(start, stop - pd.Timedelta(hours=3), freq="3h"))
    end = stop - pd.Timedelta(hours=3)
    if validate(target, VARIABLE, count, start, end):
        print("skip valid", target.name, flush=True)
        return
    target.unlink(missing_ok=True)
    last_day = (stop - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    run([str(CDO), "-L", "-O", "-P", "8", "-f", "nc4", "-z", "zip_4",
         f"remap,{p['grid']},{p['weights']}", "-setunit,mm/day", "-mulc,86400",
         f"-seldate,{start:%Y-%m-%d},{last_day}", "-selname,pr", str(raw_file(p, start.year)), str(target)], target)
    if not validate(target, VARIABLE, count, start, end):
        target.unlink(missing_ok=True)
        raise RuntimeError(f"invalid chunk {target}")


def finalize(p: dict[str, Path | str], days: int) -> None:
    files = [chunk_path(p, a, b) for a, b in chunk_bounds(days)]
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} chunks missing; first: {missing[:3]}")
    buffered = Path(p["buffered"])
    nbuf = len(pd.date_range(FILTER_START, FILTER_END, freq="3h"))
    if not validate(buffered, VARIABLE, nbuf, FILTER_START, FILTER_END):
        buffered.unlink(missing_ok=True)
        run([str(CDO), "-L", "-O", "-f", "nc4", "-z", "zip_4", "mergetime", *map(str, files), str(buffered)], buffered)
    analysis = Path(p["analysis"])
    nana = len(pd.date_range(ANALYSIS_START, ANALYSIS_END, freq="3h"))
    if not validate(analysis, VARIABLE, nana, ANALYSIS_START, ANALYSIS_END):
        analysis.unlink(missing_ok=True)
        run([str(CDO), "-L", "-O", "-f", "nc4", "-z", "zip_4", "-seldate,1980-01-01,1993-12-31", str(buffered), str(analysis)], analysis)


def filter_kelvin(p: dict[str, Path | str], workers: int) -> None:
    target = Path(p["kelvin"])
    name = "pr_kelvin"
    count = len(pd.date_range(ANALYSIS_START, ANALYSIS_END, freq="3h"))
    if not validate(target, name, count, ANALYSIS_START, ANALYSIS_END):
        target.unlink(missing_ok=True)
        wf = CCKWFilter(ds=str(p["buffered"]), var="pr", sel_dict={"lat": slice(-20, 20)}, wave_name="kelvin", units="mm day-1", spd=SPD, n_workers=workers, verbose=True, n_harm=3)
        full = wf.process().rename(name).astype("float32")
        out = full.sel(time=slice(ANALYSIS_START, ANALYSIS_END))
        out.to_dataset().to_netcdf(target, encoding={name: {"zlib": True, "complevel": 4, "dtype": "float32"}})
        del full, out
        gc.collect()
    target1980 = Path(p["kelvin1980"])
    if not validate(target1980, name, 366 * SPD, YEAR1980_START, YEAR1980_END):
        with xr.open_dataset(target) as ds:
            ds[[name]].sel(time=slice(YEAR1980_START, YEAR1980_END)).to_netcdf(target1980, encoding={name: {"zlib": True, "complevel": 4, "dtype": "float32"}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "weights", "chunk", "chunks-all", "finalize", "filter", "all"])
    ap.add_argument("--experiment", choices=["cntl", "p4k", "4co2"], default="cntl")
    ap.add_argument("--chunk-days", type=int, default=5)
    ap.add_argument("--chunk-index", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    p = paths(args.experiment, args.chunk_days)
    prepare(p)
    if args.stage == "plan":
        print(f"chunk_count={len(chunk_bounds(args.chunk_days))} array=0-{len(chunk_bounds(args.chunk_days))-1}")
    elif args.stage == "weights": weights(p)
    elif args.stage == "chunk": process_chunk(p, args.chunk_days, args.chunk_index)
    elif args.stage == "chunks-all":
        weights(p)
        for index in range(len(chunk_bounds(args.chunk_days))):
            print(f"chunk {index + 1}/{len(chunk_bounds(args.chunk_days))}", flush=True)
            process_chunk(p, args.chunk_days, index)
    elif args.stage == "finalize": finalize(p, args.chunk_days)
    elif args.stage == "filter": filter_kelvin(p, args.workers)
    elif args.stage == "all":
        weights(p)
        for index in range(len(chunk_bounds(args.chunk_days))):
            print(f"chunk {index + 1}/{len(chunk_bounds(args.chunk_days))}", flush=True)
            process_chunk(p, args.chunk_days, index)
        finalize(p, args.chunk_days)
        filter_kelvin(p, args.workers)


if __name__ == "__main__":
    main()
