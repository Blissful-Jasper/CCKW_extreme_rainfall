#!/usr/bin/env python3
"""Gather yearly MOAAP MCS outputs into one chronological analysis chain.

The yearly tracking outputs can contain repeated timestamps when runs overlap
at year boundaries or when a year is regenerated.  This script builds one
time-ordered mask dataset per experiment, drops duplicate time steps, and
relabels positive MCS IDs from each source year so IDs do not collide across
separate tracking runs.

It also concatenates the monthly track CSV files into one table.  The original
track ID is kept in ``source_track_id`` and the relabeled ID is written to
``analysis_track_id``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = PROJECT / "data/MCSs_tracking_Moaap"
DEFAULT_OUTPUT_ROOT = DEFAULT_INPUT_ROOT / "combined"
MASK_RE = re.compile(r"mcs_mask_(\d{8})\.nc$")
SUMMARY_RE = re.compile(r"monthly_tracks_(\d{6})\.csv$")


@dataclass(frozen=True)
class MaskSegment:
    path: Path
    source_key: str
    experiment: str
    offset: int
    keep_indices: np.ndarray
    first_time: pd.Timestamp
    last_time: pd.Timestamp

    @property
    def kept_steps(self) -> int:
        return int(self.keep_indices.size)


def discover_experiments(input_root: Path, requested: Iterable[str] | None) -> list[str]:
    if requested:
        return sorted({item.lower() for item in requested})
    experiments = []
    for path in input_root.glob("*_by_year"):
        if path.is_dir():
            experiments.append(path.name.removesuffix("_by_year"))
    return sorted(experiments)


def source_year_dirs(input_root: Path, experiment: str, years: set[str] | None) -> list[Path]:
    root = input_root / f"{experiment}_by_year"
    if not root.is_dir():
        raise FileNotFoundError(f"missing experiment directory: {root}")
    directories = [path for path in root.iterdir() if path.is_dir() and path.name.isdigit()]
    if years is not None:
        directories = [path for path in directories if path.name in years]
    return sorted(directories, key=lambda path: path.name)


def mask_files_for_source(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in (source_dir / "masks").glob("*/*.nc")
        if MASK_RE.match(path.name)
    )


def summary_files_for_source(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in (source_dir / "summaries").glob("monthly_tracks_*.csv")
        if SUMMARY_RE.match(path.name)
    )


def read_times(path: Path) -> np.ndarray:
    with xr.open_dataset(path, decode_times=True, cache=False) as ds:
        if "time" not in ds.coords:
            raise KeyError(f"{path} has no time coordinate")
        if "mcs_mask" not in ds.data_vars:
            raise KeyError(f"{path} has no mcs_mask variable")
        return pd.to_datetime(ds["time"].values).to_numpy()


def max_track_id_from_summaries(source_dir: Path) -> int:
    maxima = []
    for path in summary_files_for_source(source_dir):
        frame = pd.read_csv(path, usecols=["global_track_id"])
        if not frame.empty:
            maxima.append(int(frame["global_track_id"].max()))
    return max(maxima, default=0)


def build_segments(input_root: Path, experiment: str, years: set[str] | None) -> tuple[list[MaskSegment], dict[str, int]]:
    source_dirs = source_year_dirs(input_root, experiment, years)
    source_offsets: dict[str, int] = {}
    cursor = 0
    for source_dir in source_dirs:
        source_offsets[source_dir.name] = cursor
        cursor += max_track_id_from_summaries(source_dir)

    candidates = []
    for source_dir in source_dirs:
        for path in mask_files_for_source(source_dir):
            times = read_times(path)
            if times.size == 0:
                continue
            candidates.append((times[0], times[-1], source_dir.name, path, times))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], str(item[3])))

    seen: set[int] = set()
    segments: list[MaskSegment] = []
    for first, last, source_key, path, times in candidates:
        keep = []
        for index, value in enumerate(times.astype("datetime64[ns]").astype("int64")):
            value_ns = int(value)
            if value_ns in seen:
                continue
            seen.add(value_ns)
            keep.append(index)
        if not keep:
            continue
        keep_indices = np.asarray(keep, dtype=np.int64)
        kept_times = times[keep_indices]
        segments.append(
            MaskSegment(
                path=path,
                source_key=source_key,
                experiment=experiment,
                offset=source_offsets[source_key],
                keep_indices=keep_indices,
                first_time=pd.Timestamp(kept_times[0]),
                last_time=pd.Timestamp(kept_times[-1]),
            )
        )
    return segments, source_offsets


def open_segment(segment: MaskSegment, time_chunk: int) -> xr.Dataset:
    ds = xr.open_dataset(segment.path, decode_times=True, chunks={"time": time_chunk})
    ds = ds.isel(time=segment.keep_indices)
    ds = ds[["mcs_mask"]]
    if segment.offset:
        mask = ds["mcs_mask"]
        ds["mcs_mask"] = xr.where(mask > 0, mask + np.int32(segment.offset), mask).astype("int32")
    ds.attrs.update(
        {
            "experiment": segment.experiment,
            "source_file": str(segment.path),
            "source_year": segment.source_key,
            "source_id_offset": segment.offset,
        }
    )
    return ds


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_masks(
    segments: list[MaskSegment],
    output_path: Path,
    output_format: str,
    time_chunk: int,
    overwrite: bool,
) -> None:
    if output_format == "zarr":
        try:
            import zarr  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "Cannot write Zarr because the zarr package cannot be imported in this environment. "
                "Run again with --format netcdf, or repair the conda zarr installation."
            ) from exc

    if not segments:
        raise ValueError("no mask segments selected")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")

    datasets = [open_segment(segment, time_chunk) for segment in segments]
    combined = xr.concat(
        datasets,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        combine_attrs="drop_conflicts",
    ).sortby("time")
    _, unique_index = np.unique(combined["time"].values, return_index=True)
    combined = combined.isel(time=np.sort(unique_index))
    combined.attrs.update(
        {
            "title": "Chronological MOAAP MCS mask chain",
            "note": "Duplicate timestamps removed; positive IDs offset by source year to avoid collisions.",
            "duplicate_time_policy": "keep first file in chronological source order",
        }
    )
    encoding = {"mcs_mask": {"dtype": "int32", "chunksizes": (time_chunk, combined.sizes["lat"], combined.sizes["lon"])}}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "zarr":
        combined.to_zarr(output_path, mode="w" if overwrite else "w-", encoding={"mcs_mask": {"chunks": encoding["mcs_mask"]["chunksizes"]}})
    else:
        encoding["mcs_mask"].update({"zlib": True, "complevel": 4, "shuffle": True})
        temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp.nc")
        combined.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        os.replace(temporary, output_path)


def combine_summaries(input_root: Path, experiment: str, years: set[str] | None, offsets: dict[str, int]) -> pd.DataFrame:
    frames = []
    for source_dir in source_year_dirs(input_root, experiment, years):
        offset = offsets.get(source_dir.name, 0)
        for path in summary_files_for_source(source_dir):
            month = SUMMARY_RE.match(path.name).group(1)  # type: ignore[union-attr]
            frame = pd.read_csv(path)
            if frame.empty:
                continue
            frame.insert(0, "experiment", experiment)
            frame.insert(1, "source_year", source_dir.name)
            frame.insert(2, "source_month", month)
            frame.insert(3, "source_file", str(path))
            frame["source_track_id"] = frame["global_track_id"].astype("int64")
            frame["analysis_track_id"] = frame["source_track_id"] + int(offset)
            frame["start_time"] = pd.to_datetime(frame["start_time"])
            frame["end_time"] = pd.to_datetime(frame["end_time"])
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["start_time", "end_time", "experiment", "analysis_track_id", "source_month"])
    combined = combined.drop_duplicates(
        subset=["experiment", "source_year", "source_month", "source_track_id", "start_time", "end_time"],
        keep="first",
    )
    return combined


def write_summary(frame: pd.DataFrame, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def parse_years(value: str | None) -> set[str] | None:
    if not value:
        return None
    years: set[str] = set()
    for token in value.replace(",", " ").split():
        if "-" in token:
            start, end = token.split("-", 1)
            years.update(str(year) for year in range(int(start), int(end) + 1))
        else:
            years.add(token)
    return years


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--experiment", action="append", help="Experiment to gather, e.g. cntl or p4k. May be repeated.")
    parser.add_argument("--years", help="Year list/range, e.g. 1980 or 1980-1993. Default: all found.")
    parser.add_argument("--format", choices=("netcdf", "zarr"), default="netcdf")
    parser.add_argument("--time-chunk", type=int, default=72)
    parser.add_argument("--skip-masks", action="store_true", help="Only gather monthly track CSV files.")
    parser.add_argument("--skip-summaries", action="store_true", help="Only gather mask files.")
    parser.add_argument("--dry-run", action="store_true", help="Report selected files and duplicate removal without writing outputs.")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    years = parse_years(args.years)
    experiments = discover_experiments(args.input_root, args.experiment)
    if not experiments:
        raise SystemExit(f"no *_by_year experiment directories found in {args.input_root}")

    for experiment in experiments:
        segments, offsets = build_segments(args.input_root, experiment, years)
        steps = sum(segment.kept_steps for segment in segments)
        duplicate_steps = sum(len(read_times(path)) for source in source_year_dirs(args.input_root, experiment, years) for path in mask_files_for_source(source)) - steps
        summary = combine_summaries(args.input_root, experiment, years, offsets)

        suffix = "zarr" if args.format == "zarr" else "nc"
        mask_path = args.output_root / experiment / f"{experiment}_mcs_mask_timechain.{suffix}"
        summary_path = args.output_root / experiment / f"{experiment}_monthly_tracks_timechain.csv"
        manifest_path = args.output_root / experiment / "gather_manifest.json"

        print(
            json.dumps(
                {
                    "experiment": experiment,
                    "mask_files_used": len(segments),
                    "unique_time_steps": int(steps),
                    "duplicate_time_steps_removed": int(duplicate_steps),
                    "first_time": str(min((segment.first_time for segment in segments), default="")),
                    "last_time": str(max((segment.last_time for segment in segments), default="")),
                    "summary_rows": int(len(summary)),
                    "source_offsets": offsets,
                    "mask_output": str(mask_path),
                    "summary_output": str(summary_path),
                },
                indent=2,
                sort_keys=True,
            )
        )
        if args.dry_run:
            continue
        if not args.skip_masks:
            write_masks(segments, mask_path, args.format, args.time_chunk, args.overwrite)
        if not args.skip_summaries:
            write_summary(summary, summary_path, args.overwrite)
        atomic_json(
            manifest_path,
            {
                "experiment": experiment,
                "input_root": str(args.input_root),
                "years": sorted(years) if years is not None else "all",
                "format": args.format,
                "time_chunk": args.time_chunk,
                "mask_output": str(mask_path) if not args.skip_masks else None,
                "summary_output": str(summary_path) if not args.skip_summaries else None,
                "mask_files_used": len(segments),
                "unique_time_steps": int(steps),
                "duplicate_time_steps_removed": int(duplicate_steps),
                "source_offsets": offsets,
                "segments": [
                    {
                        "path": str(segment.path),
                        "source_year": segment.source_key,
                        "offset": segment.offset,
                        "kept_steps": segment.kept_steps,
                        "first_time": str(segment.first_time),
                        "last_time": str(segment.last_time),
                    }
                    for segment in segments
                ],
            },
        )


if __name__ == "__main__":
    main()
