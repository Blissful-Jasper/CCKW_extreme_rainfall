#!/usr/bin/env python3
"""Run one restartable TOOCAN mask-only segment with temporal context."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from netCDF4 import Dataset


DEFAULT_TOOCAN = Path("/work/mh1498/m301257/toocan/toocan-python")
DEFAULT_OUTPUT = DEFAULT_TOOCAN / "outputs/C5_mask_10day_v1"
TEMPORAL_MINUTES = 20


def parse_date(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d")


def load_helpers(toocan: Path):
    sys.path.insert(0, str(toocan / "scripts"))
    from run_monthly_segment import (  # pylint: disable=import-outside-toplevel
        archive_bounds,
        experiment_configs,
        read_config_value,
        write_runtime_config,
        write_runtime_geo_config,
    )

    return (
        archive_bounds,
        experiment_configs,
        read_config_value,
        write_runtime_config,
        write_runtime_geo_config,
    )


def segment_bounds(year: int, index: int, segment_days: int) -> tuple[datetime, datetime]:
    year_start = datetime(year, 1, 1)
    year_end = datetime(year, 12, 31, 23, 40)
    core_start = year_start + timedelta(days=index * segment_days)
    if core_start > year_end:
        raise ValueError(f"segment index {index} is outside {year}")
    core_end = min(
        core_start + timedelta(days=segment_days) - timedelta(minutes=TEMPORAL_MINUTES),
        year_end,
    )
    return core_start, core_end


def validate_daily_masks(
    segment_root: Path,
    context_start: datetime,
    context_end: datetime,
) -> list[str]:
    """Return validation problems for the expected daily context masks."""
    expected_slots = 24 * 60 // TEMPORAL_MINUTES
    problems: list[str] = []
    current = context_start.date()
    final = context_end.date()

    while current <= final:
        name = f"ToocanCloudMask_{current:%Y%m%d}.nc"
        pattern = (
            f"toocan_*/*/{current:%Y}/{current:%Y_%m_%d}/{name}"
        )
        candidates = list(segment_root.glob(pattern))
        if len(candidates) != 1:
            problems.append(
                f"{current}: expected one mask, found {len(candidates)}"
            )
            current += timedelta(days=1)
            continue

        path = candidates[0]
        try:
            with Dataset(path, "r") as dataset:
                time_size = len(dataset.dimensions["time"])
                if time_size != expected_slots:
                    problems.append(
                        f"{current}: expected {expected_slots} time slots, found {time_size}"
                    )
                if "DCS_number" not in dataset.variables:
                    problems.append(f"{current}: missing DCS_number")
                elif dataset.variables["DCS_number"].shape[0] != expected_slots:
                    problems.append(
                        f"{current}: DCS_number has "
                        f"{dataset.variables['DCS_number'].shape[0]} time slots"
                    )
        except (KeyError, OSError) as exc:
            problems.append(f"{current}: unreadable mask ({exc})")
        current += timedelta(days=1)

    return problems


def clean_segment_outputs(segment_root: Path) -> None:
    """Remove only recomputable output trees while preserving runtime state."""
    for output_dir in segment_root.glob("toocan_*"):
        if output_dir.is_dir():
            shutil.rmtree(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("cntl", "p4k"), required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--segment-index", type=int, required=True)
    parser.add_argument("--segment-days", type=int, default=10)
    parser.add_argument("--context-days", type=int, default=1)
    parser.add_argument(
        "--context-floor",
        default="1980-01-01",
        help="Do not request context before this date.",
    )
    parser.add_argument("--toocan", type=Path, default=DEFAULT_TOOCAN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.segment_days < 1:
        raise ValueError("--segment-days must be positive")
    if args.context_days < 0:
        raise ValueError("--context-days cannot be negative")

    toocan = args.toocan.resolve()
    output_root = args.output_root.resolve()
    (
        archive_bounds,
        experiment_configs,
        read_config_value,
        write_runtime_config,
        write_runtime_geo_config,
    ) = load_helpers(toocan)

    core_start, core_end = segment_bounds(
        args.year, args.segment_index, args.segment_days
    )
    segment_id = f"{core_start:%Y%m%d}_{core_end:%Y%m%d}"
    segment_root = (
        output_root / args.experiment / "segments" / str(args.year) / segment_id
    )
    marker = segment_root / ".state/detect.done.json"

    print(f"[SEGMENT] {args.experiment} {segment_id} detect", flush=True)
    print(f"[CORE] {core_start} to {core_end}", flush=True)

    toocan_template, geo_template = experiment_configs(args.experiment)
    temporal_minutes = int(read_config_value(geo_template, "temporalresolution"))
    if temporal_minutes != TEMPORAL_MINUTES:
        raise ValueError(
            f"expected {TEMPORAL_MINUTES}-minute input, found {temporal_minutes}"
        )

    # The P4K 1979 filenames are shifted relative to their internal time values.
    # Clamping the first analysis segment at 1980-01-01 avoids requesting that
    # malformed boundary while all later segments retain one day of context.
    context_floor = parse_date(args.context_floor)
    context_delta = timedelta(days=args.context_days)

    if args.dry_run:
        provisional_start = max(core_start - context_delta, context_floor)
        provisional_end = core_end + context_delta
        print(f"[CONTEXT] {provisional_start} to {provisional_end}", flush=True)
        print(f"[OUTPUT] {segment_root}", flush=True)
        return

    state_dir = segment_root / ".state"
    state_dir.mkdir(parents=True, exist_ok=True)
    runtime_config = state_dir / "fileparam_TOOCAN.runtime.dat"
    runtime_geo_config = state_dir / "fileparam_GEO.runtime.dat"
    write_runtime_config(toocan_template, segment_root, runtime_config)
    archive_root = write_runtime_geo_config(geo_template, runtime_geo_config)
    archive_start, archive_end = archive_bounds(archive_root, temporal_minutes)
    context_start = max(core_start - context_delta, context_floor, archive_start)
    context_end = min(core_end + context_delta, archive_end)
    if context_start > core_start or context_end < core_end:
        raise ValueError(
            f"core period {core_start} to {core_end} is outside available archive"
        )

    if marker.exists() and not args.force:
        problems = validate_daily_masks(segment_root, context_start, context_end)
        if not problems:
            print(
                f"[CHECKPOINT] {segment_id} is complete and validated; skipping.",
                flush=True,
            )
            return
        print(
            f"[CHECKPOINT] {segment_id} marker is invalid; rerunning segment:",
            flush=True,
        )
        for problem in problems[:10]:
            print(f"  - {problem}", flush=True)
        marker.unlink()

    # Segment-level restart means partial masks from a failed attempt must not
    # be merged into the new calculation.  Keep .state configs, but rebuild all
    # masks and navigation data for this segment from source input.
    clean_segment_outputs(segment_root)

    print(f"[CONTEXT] {context_start} to {context_end}", flush=True)
    print(f"[OUTPUT] {segment_root}", flush=True)
    command = [
        sys.executable,
        "-m",
        "toocan.run_toocan",
        str(runtime_config),
        str(runtime_geo_config),
        str(context_start.year),
        str(context_start.month),
        str(context_start.day),
        str(context_start.hour),
        str(context_start.minute),
        str(context_end.year),
        str(context_end.month),
        str(context_end.day),
        str(context_end.hour),
        str(context_end.minute),
        "0",
        "359.9",
        "-30",
        "30",
    ]
    subprocess.run(command, cwd=toocan, check=True)

    problems = validate_daily_masks(segment_root, context_start, context_end)
    if problems:
        summary = "; ".join(problems[:10])
        raise RuntimeError(
            f"segment {segment_id} finished but output validation failed: {summary}"
        )

    completion = {
        "experiment": args.experiment,
        "year": args.year,
        "segment": segment_id,
        "stage": "detect",
        "segment_days": args.segment_days,
        "context_days": args.context_days,
        "core_start": core_start.isoformat(),
        "core_end": core_end.isoformat(),
        "context_start": context_start.isoformat(),
        "context_end": context_end.isoformat(),
        "input_archive_root": str(archive_root),
        "output_root": str(segment_root),
    }
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(completion, indent=2) + "\n")
    temporary.replace(marker)
    print(f"[CHECKPOINT] wrote {marker}", flush=True)


if __name__ == "__main__":
    main()
