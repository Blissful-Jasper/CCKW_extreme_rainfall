#!/usr/bin/env python3
"""Combine MOAAP MCS tracking outputs for cntl/p4k into analysis files.

The MOAAP runner writes daily mask files and monthly track-summary CSV files
under directories such as::

    data/MCSs_tracking_Moaap/cntl_by_year/1980/
    data/MCSs_tracking_Moaap/p4k_by_year/1980/

Daily mask files can overlap in time when a period is regenerated or when
multiple source-year directories are merged.  This script uses CDO
``mergetime,skip_same_time=1`` so duplicate timestamps are kept only once.
Summary CSV files are concatenated with source metadata and duplicate rows are
removed.

Examples
--------
Monthly output, both experiments, all discovered years::

    python scripts/combine_moaap_mcs_tracking.py --output-mode month --overwrite

One yearly file per experiment for 1980::

    python scripts/combine_moaap_mcs_tracking.py --years 1980 --output-mode year --overwrite

Dry-run only::

    python scripts/combine_moaap_mcs_tracking.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = PROJECT / "data" / "MCSs_tracking_Moaap"
DEFAULT_OUTPUT_ROOT = DEFAULT_INPUT_ROOT / "combined"

MASK_RE = re.compile(r"mcs_mask_(\d{8})\.nc$")
SUMMARY_RE = re.compile(r"monthly_tracks_(\d{6})\.csv$")


@dataclass(frozen=True)
class SourceFile:
    path: Path
    experiment: str
    source_year: str
    date_key: str

    @property
    def month_key(self) -> str:
        return self.date_key[:6]


def parse_years(value: str | None) -> set[str] | None:
    if not value:
        return None
    years: set[str] = set()
    for token in value.replace(",", " ").split():
        if "-" in token:
            start, end = token.split("-", 1)
            years.update(str(year) for year in range(int(start), int(end) + 1))
        else:
            years.add(str(int(token)))
    return years


def discover_experiments(input_root: Path, requested: Iterable[str] | None) -> list[str]:
    if requested:
        return sorted({item.lower() for item in requested})
    return sorted(
        path.name.removesuffix("_by_year")
        for path in input_root.glob("*_by_year")
        if path.is_dir()
    )


def source_year_dirs(input_root: Path, experiment: str, years: set[str] | None) -> list[Path]:
    root = input_root / f"{experiment}_by_year"
    if not root.is_dir():
        raise FileNotFoundError(f"Missing experiment directory: {root}")
    paths = [path for path in root.iterdir() if path.is_dir() and path.name.isdigit()]
    if years is not None:
        paths = [path for path in paths if path.name in years]
    return sorted(paths, key=lambda path: path.name)


def discover_mask_files(input_root: Path, experiment: str, years: set[str] | None) -> list[SourceFile]:
    files: list[SourceFile] = []
    for source_dir in source_year_dirs(input_root, experiment, years):
        for path in sorted((source_dir / "masks").glob("*/*.nc")):
            match = MASK_RE.match(path.name)
            if not match:
                continue
            files.append(SourceFile(path, experiment, source_dir.name, match.group(1)))
    return sorted(files, key=lambda item: (item.date_key, item.source_year, str(item.path)))


def discover_summary_files(input_root: Path, experiment: str, years: set[str] | None) -> list[SourceFile]:
    files: list[SourceFile] = []
    for source_dir in source_year_dirs(input_root, experiment, years):
        for path in sorted((source_dir / "summaries").glob("monthly_tracks_*.csv")):
            match = SUMMARY_RE.match(path.name)
            if not match:
                continue
            files.append(SourceFile(path, experiment, source_dir.name, match.group(1)))
    return sorted(files, key=lambda item: (item.date_key, item.source_year, str(item.path)))


def group_masks(files: list[SourceFile], output_mode: str) -> dict[str, list[SourceFile]]:
    grouped: dict[str, list[SourceFile]] = defaultdict(list)
    for item in files:
        key = item.date_key[:6] if output_mode == "month" else item.date_key[:4]
        grouped[key].append(item)
    return dict(sorted(grouped.items()))


def cdo_merge_time(
    cdo: str,
    files: list[SourceFile],
    output_path: Path,
    overwrite: bool,
    compression: str,
) -> None:
    if not files:
        return
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp.nc")
    try:
        command = [
            cdo,
            "-O",
            "-L",
            "-f",
            "nc4",
            "-z",
            compression,
            "-mergetime,skip_same_time=1",
            *[str(item.path) for item in files],
            str(tmp_output),
        ]
        subprocess.run(command, check=True)
        os.replace(tmp_output, output_path)
    finally:
        tmp_output.unlink(missing_ok=True)


def combine_summaries(files: list[SourceFile]) -> tuple[list[str], list[dict[str, str]]]:
    fieldnames: list[str] | None = None
    rows_by_key: OrderedDict[tuple[str, ...], dict[str, str]] = OrderedDict()
    for item in files:
        with item.path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            if fieldnames is None:
                fieldnames = list(reader.fieldnames)
            elif fieldnames != list(reader.fieldnames):
                raise ValueError(f"CSV columns differ in {item.path}")
            for row in reader:
                enriched = {
                    "experiment": item.experiment,
                    "source_year": item.source_year,
                    "source_month": item.date_key,
                    "source_file": str(item.path),
                    **row,
                }
                key = (
                    item.experiment,
                    item.source_year,
                    item.date_key,
                    row.get("global_track_id", ""),
                    row.get("start_time", ""),
                    row.get("end_time", ""),
                )
                rows_by_key.setdefault(key, enriched)

    if fieldnames is None:
        return [], []
    output_fields = ["experiment", "source_year", "source_month", "source_file", *fieldnames]
    rows = sorted(
        rows_by_key.values(),
        key=lambda row: (
            row.get("start_time", ""),
            row.get("end_time", ""),
            row.get("experiment", ""),
            int(row.get("global_track_id") or 0),
            row.get("source_month", ""),
        ),
    )
    return output_fields, rows


def write_summary_csv(fieldnames: list[str], rows: list[dict[str, str]], output_path: Path, overwrite: bool) -> None:
    if not fieldnames:
        return
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_output, output_path)
    finally:
        tmp_output.unlink(missing_ok=True)


def write_manifest(path: Path, payload: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_output, path)
    finally:
        tmp_output.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--experiment", action="append", help="Experiment name, e.g. cntl or p4k. May be repeated.")
    parser.add_argument("--years", help="Year list/range, e.g. 1980 or 1980-1993. Default: all discovered years.")
    parser.add_argument("--output-mode", choices=("month", "year"), default="month")
    parser.add_argument("--skip-masks", action="store_true")
    parser.add_argument("--skip-summaries", action="store_true")
    parser.add_argument("--compression", default="zip_4", help="CDO NetCDF4 compression, e.g. zip_1..zip_9.")
    parser.add_argument("--cdo", default=shutil.which("cdo") or "cdo")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    years = parse_years(args.years)
    experiments = discover_experiments(args.input_root, args.experiment)
    if not experiments:
        raise SystemExit(f"No *_by_year experiment directories found in {args.input_root}")

    manifest: dict[str, dict] = {}
    for experiment in experiments:
        masks = discover_mask_files(args.input_root, experiment, years)
        summaries = discover_summary_files(args.input_root, experiment, years)
        mask_groups = group_masks(masks, args.output_mode)
        exp_output = args.output_root / experiment
        summary_fields, summary_rows = combine_summaries(summaries)

        print(
            json.dumps(
                {
                    "experiment": experiment,
                    "source_years": sorted({item.source_year for item in masks + summaries}),
                    "mask_files": len(masks),
                    "mask_outputs": len(mask_groups),
                    "summary_files": len(summaries),
                    "summary_rows_unique": len(summary_rows),
                    "output_dir": str(exp_output),
                },
                indent=2,
                sort_keys=True,
            )
        )

        mask_outputs: list[str] = []
        if not args.dry_run and not args.skip_masks:
            for key, items in mask_groups.items():
                out_name = f"{experiment}_mcs_mask_{key}.nc"
                output_path = exp_output / ("monthly_masks" if args.output_mode == "month" else "yearly_masks") / out_name
                print(f"[{experiment}] writing {output_path} from {len(items)} daily files")
                cdo_merge_time(args.cdo, items, output_path, args.overwrite, args.compression)
                mask_outputs.append(str(output_path))

        summary_output = exp_output / f"{experiment}_monthly_tracks_combined.csv"
        if not args.dry_run and not args.skip_summaries:
            print(f"[{experiment}] writing {summary_output} with {len(summary_rows)} rows")
            write_summary_csv(summary_fields, summary_rows, summary_output, args.overwrite)

        manifest[experiment] = {
            "experiment": experiment,
            "input_root": str(args.input_root),
            "output_mode": args.output_mode,
            "years": sorted(years) if years is not None else "all",
            "mask_files": len(masks),
            "mask_groups": {key: len(value) for key, value in mask_groups.items()},
            "mask_outputs": mask_outputs,
            "summary_files": len(summaries),
            "summary_rows_unique": len(summary_rows),
            "summary_output": str(summary_output) if not args.skip_summaries else None,
            "duplicate_policy": {
                "masks": "CDO mergetime,skip_same_time=1 keeps the first consecutive duplicate timestamp after sorting by time.",
                "summaries": "Rows are unique by experiment, source_year, source_month, global_track_id, start_time, end_time.",
            },
        }

    if not args.dry_run:
        write_manifest(args.output_root / "combine_moaap_mcs_tracking_manifest.json", manifest, args.overwrite)


if __name__ == "__main__":
    main()
