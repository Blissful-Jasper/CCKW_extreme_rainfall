#!/usr/bin/env python3
"""Collect non-overlapping core-day masks from completed TOOCAN segments."""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import os
import re
from datetime import date, datetime
from pathlib import Path


DEFAULT_TOOCAN = Path("/work/mh1498/m301257/toocan/toocan-python")
MASK_PATTERN = re.compile(r"^ToocanCloudMask_(\d{8})\.nc$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("cntl", "p4k"), required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_TOOCAN / "outputs/C5_mask_10day_v1",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_TOOCAN / "outputs/C5_masks_nonoverlap",
    )
    parser.add_argument("--expected-segments", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def marker_date(value: str) -> date:
    return datetime.fromisoformat(value).date()


def main() -> None:
    args = parse_args()
    segment_root = (
        args.input_root.resolve()
        / args.experiment
        / "segments"
        / str(args.year)
    )
    markers = sorted(segment_root.glob("*/.state/detect.done.json"))
    if len(markers) != args.expected_segments:
        raise RuntimeError(
            f"expected {args.expected_segments} completed segments, found {len(markers)}"
        )

    selected: dict[date, tuple[Path, str]] = {}
    for marker in markers:
        metadata = json.loads(marker.read_text())
        core_start = marker_date(metadata["core_start"])
        core_end = marker_date(metadata["core_end"])
        segment = metadata["segment"]
        segment_dir = marker.parent.parent
        for source in segment_dir.rglob("ToocanCloudMask_*.nc"):
            match = MASK_PATTERN.match(source.name)
            if not match:
                continue
            mask_date = datetime.strptime(match.group(1), "%Y%m%d").date()
            if not core_start <= mask_date <= core_end:
                continue
            if mask_date in selected:
                raise RuntimeError(
                    f"duplicate core date {mask_date}: {selected[mask_date][0]} and {source}"
                )
            selected[mask_date] = (source, segment)

    year_start = date(args.year, 1, 1)
    year_end = date(args.year, 12, 31)
    expected_days = (year_end - year_start).days + 1
    if len(selected) != expected_days:
        present = set(selected)
        missing = [
            year_start.fromordinal(year_start.toordinal() + offset)
            for offset in range(expected_days)
            if year_start.fromordinal(year_start.toordinal() + offset) not in present
        ]
        raise RuntimeError(
            f"expected {expected_days} core masks, found {len(selected)}; "
            f"missing={missing[:10]}"
        )

    output_year = args.output_root.resolve() / args.experiment / str(args.year)
    manifest_rows: list[tuple[str, str, str, str]] = []
    for mask_date in sorted(selected):
        source, segment = selected[mask_date]
        stamp = mask_date.strftime("%Y%m%d")
        destination = (
            output_year
            / mask_date.strftime("%Y_%m_%d")
            / f"ToocanCloudMask_{stamp}.nc"
        )
        manifest_rows.append((stamp, segment, str(source), str(destination)))
        if args.dry_run:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if os.path.samefile(source, destination):
                continue
            if not filecmp.cmp(source, destination, shallow=False):
                raise RuntimeError(f"different destination already exists: {destination}")
            continue
        os.link(source, destination)

    print(
        f"validated {len(markers)} segments and {len(selected)} unique core masks",
        flush=True,
    )
    if args.dry_run:
        print(f"dry run: would write below {output_year}", flush=True)
        return

    manifest = args.output_root.resolve() / args.experiment / f"mask_manifest_{args.year}.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("date", "segment", "source", "destination"))
        writer.writerows(manifest_rows)
    temporary.replace(manifest)
    print(f"wrote clean mask hierarchy and manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
