#!/usr/bin/env python3
"""Compute one mask segment locally, then verify and atomically install it."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from netCDF4 import Dataset


PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
DEFAULT_TOOCAN = Path("/work/mh1498/m301257/toocan/toocan-python")
DEFAULT_FINAL_OUTPUT = DEFAULT_TOOCAN / "outputs/C5_mask_10day_v1"

sys.path.insert(0, str(PROJECT / "scripts"))
from run_toocan_mask_segment import (  # noqa: E402
    segment_bounds,
    validate_daily_masks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("cntl", "p4k"), required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--segment-index", type=int, required=True)
    parser.add_argument("--segment-days", type=int, default=10)
    parser.add_argument("--context-days", type=int, default=1)
    parser.add_argument("--context-floor", default="1980-01-01")
    parser.add_argument("--toocan", type=Path, default=DEFAULT_TOOCAN)
    parser.add_argument("--final-output-root", type=Path, default=DEFAULT_FINAL_OUTPUT)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--install-lock", type=Path, required=True)
    return parser.parse_args()


def marker_problems(segment_root: Path) -> list[str]:
    marker = segment_root / ".state/detect.done.json"
    if not marker.is_file():
        return ["completion marker is missing"]
    try:
        metadata = json.loads(marker.read_text())
        return validate_daily_masks(
            segment_root,
            datetime.fromisoformat(metadata["context_start"]),
            datetime.fromisoformat(metadata["context_end"]),
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"invalid completion marker: {exc}"]


def deep_marker_problems(segment_root: Path) -> list[str]:
    """Validate metadata and force every compressed mask chunk to be read."""
    problems = marker_problems(segment_root)
    if problems:
        return problems

    marker = segment_root / ".state/detect.done.json"
    metadata = json.loads(marker.read_text())
    current = datetime.fromisoformat(metadata["context_start"]).date()
    final = datetime.fromisoformat(metadata["context_end"]).date()
    while current <= final:
        name = f"ToocanCloudMask_{current:%Y%m%d}.nc"
        pattern = f"toocan_*/*/{current:%Y}/{current:%Y_%m_%d}/{name}"
        path = next(iter(segment_root.glob(pattern)))
        try:
            with Dataset(path, "r") as dataset:
                variable = dataset.variables["DCS_number"]
                for start in range(0, 72, 6):
                    block = variable[start : start + 6, ...]
                    if block.shape[0] != min(6, 72 - start):
                        problems.append(
                            f"{current}: short DCS_number block at time {start}"
                        )
                        break
        except (KeyError, OSError, RuntimeError) as exc:
            problems.append(f"{current}: full data read failed ({exc})")
        current += timedelta(days=1)
    return problems


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def retry(label: str, operation, attempts: int = 5):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except OSError as exc:
            last_error = exc
            if attempt == attempts:
                break
            delay = attempt * 2
            print(
                f"[RETRY] {label} failed ({attempt}/{attempts}): {exc}; "
                f"waiting {delay}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"{label} failed after {attempts} attempts") from last_error


def copy_file_verified(source: Path, destination: Path) -> None:
    source_digest = sha256(source)
    temporary = destination.with_name(
        f".{destination.name}.copy.{os.getpid()}.{uuid4().hex}"
    )

    def copy_once() -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.unlink(missing_ok=True)
        with source.open("rb") as source_handle, temporary.open("xb") as target:
            shutil.copyfileobj(source_handle, target, length=8 * 1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        if sha256(temporary) != source_digest:
            raise OSError(f"SHA-256 mismatch while copying {source}")
        os.replace(temporary, destination)
        fsync_directory(destination.parent)

    try:
        retry(f"copy {source.name}", copy_once)
    finally:
        temporary.unlink(missing_ok=True)


def copy_tree_verified(source_root: Path, destination_root: Path) -> None:
    destination_root.mkdir(parents=True, exist_ok=False)
    for source in sorted(source_root.rglob("*")):
        relative = source.relative_to(source_root)
        destination = destination_root / relative
        if source.is_dir():
            retry(
                f"create directory {relative}",
                lambda destination=destination: destination.mkdir(
                    parents=True, exist_ok=True
                ),
            )
        elif source.is_file():
            copy_file_verified(source, destination)
        else:
            raise RuntimeError(f"unsupported staged path: {source}")


def rewrite_staged_metadata(segment_root: Path, final_segment_root: Path) -> None:
    marker = segment_root / ".state/detect.done.json"
    metadata = json.loads(marker.read_text())
    metadata["output_root"] = str(final_segment_root)
    marker.write_text(json.dumps(metadata, indent=2) + "\n")

    runtime = segment_root / ".state/fileparam_TOOCAN.runtime.dat"
    lines = []
    for line in runtime.read_text().splitlines():
        if line.strip().startswith("pathout_TOOCAN"):
            lines.append(f"pathout_TOOCAN = {final_segment_root}")
        else:
            lines.append(line)
    runtime.write_text("\n".join(lines) + "\n")


def install_segment(
    staged_segment: Path,
    final_segment: Path,
    install_lock: Path,
) -> None:
    install_lock.parent.mkdir(parents=True, exist_ok=True)
    with install_lock.open("a+") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        print(f"[INSTALL] acquired lock for {final_segment.name}", flush=True)

        parent = final_segment.parent
        parent.mkdir(parents=True, exist_ok=True)
        token = f"{os.environ.get('SLURM_JOB_ID', 'local')}.{os.getpid()}"
        incoming = parent / f".{final_segment.name}.incoming.{token}"
        backup = parent / f".{final_segment.name}.replaced.{token}"
        if incoming.exists():
            shutil.rmtree(incoming)
        if backup.exists():
            shutil.rmtree(backup)

        copy_tree_verified(staged_segment, incoming)
        incoming_problems = deep_marker_problems(incoming)
        if incoming_problems:
            raise RuntimeError(
                "copied segment validation failed: " + "; ".join(incoming_problems)
            )

        had_previous = final_segment.exists()
        if had_previous:
            retry(
                f"move old segment {final_segment.name}",
                lambda: os.replace(final_segment, backup),
            )
        try:
            retry(
                f"install segment {final_segment.name}",
                lambda: os.replace(incoming, final_segment),
            )
        except Exception:
            if had_previous and backup.exists() and not final_segment.exists():
                os.replace(backup, final_segment)
            raise

        final_problems = marker_problems(final_segment)
        if final_problems:
            failed = parent / f".{final_segment.name}.failed-install.{token}"
            os.replace(final_segment, failed)
            if had_previous and backup.exists():
                os.replace(backup, final_segment)
            raise RuntimeError(
                "installed segment validation failed: " + "; ".join(final_problems)
            )

        fsync_directory(parent)
        if backup.exists():
            try:
                shutil.rmtree(backup)
            except OSError as exc:
                print(f"[WARNING] could not remove old segment backup: {exc}", flush=True)
        print(f"[INSTALL] verified {final_segment}", flush=True)


def main() -> None:
    args = parse_args()
    core_start, core_end = segment_bounds(
        args.year, args.segment_index, args.segment_days
    )
    segment_id = f"{core_start:%Y%m%d}_{core_end:%Y%m%d}"
    final_output_root = args.final_output_root.resolve()
    final_segment = (
        final_output_root
        / args.experiment
        / "segments"
        / str(args.year)
        / segment_id
    )

    existing_problems = marker_problems(final_segment)
    if not existing_problems:
        print(f"[CHECKPOINT] {segment_id} is complete and validated; skipping.", flush=True)
        return
    print(f"[REBUILD] {segment_id}: {'; '.join(existing_problems[:5])}", flush=True)

    scratch_output = args.scratch_root.resolve() / "outputs"
    staged_segment = (
        scratch_output
        / args.experiment
        / "segments"
        / str(args.year)
        / segment_id
    )
    command = [
        sys.executable,
        str(PROJECT / "scripts/run_toocan_mask_segment.py"),
        "--experiment", args.experiment,
        "--year", str(args.year),
        "--segment-index", str(args.segment_index),
        "--segment-days", str(args.segment_days),
        "--context-days", str(args.context_days),
        "--context-floor", args.context_floor,
        "--toocan", str(args.toocan.resolve()),
        "--output-root", str(scratch_output),
        "--force",
    ]
    subprocess.run(command, cwd=PROJECT, check=True)

    staged_problems = deep_marker_problems(staged_segment)
    if staged_problems:
        raise RuntimeError(
            "local staged segment validation failed: " + "; ".join(staged_problems)
        )
    rewrite_staged_metadata(staged_segment, final_segment)
    install_segment(staged_segment, final_segment, args.install_lock.resolve())
    shutil.rmtree(staged_segment)


if __name__ == "__main__":
    main()
