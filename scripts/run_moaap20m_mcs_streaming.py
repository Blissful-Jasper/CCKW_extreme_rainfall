#!/usr/bin/env python3
"""Chunked 20-minute MOAAP-style MCS tracking with restartable outputs.

This runner keeps the MCS criteria in ``MCS_tracking.py`` and changes only the
execution layout:

1. ``run-chunk`` labels raw precipitation and cold-cloud 3-D objects for a
   small time block.
2. ``build-maps`` stitches adjacent chunk labels with union-find.
3. ``finalize-month`` applies the original MCS filters after stitching and
   publishes daily masks plus a monthly track table.

The chunk labels intentionally keep raw threshold-connected components.  The
min-area/min-lifetime filters are applied after boundary stitching so objects
crossing a chunk edge are not dropped prematurely.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.ndimage import gaussian_filter


WORK_ROOT = Path(__file__).resolve().parents[2]
PROJECT = WORK_ROOT / "code_extreme_event"
if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))

from MCS_tracking import (  # noqa: E402
    ConnectLon,
    MCSTrackingConfig,
    _select_mcs_precipitation_objects,
    calc_grid_distance_area,
)


LOG = logging.getLogger("moaap20m_mcs")
PIPELINE_VERSION = "0.1.0"
DEFAULT_SOURCE_PARENT = PROJECT / "data/mcs_tracking_inputs_0p1deg_tropics_cdo_daily"
DEFAULT_OUTPUT_PARENT = PROJECT / "data/mcs_tracking/moaap20m"
DEFAULT_START = "1980-01-01"
DEFAULT_END = "1993-12-31"


@dataclass(frozen=True)
class Settings:
    experiment: str
    source_root: str
    output_root: str
    start: str = DEFAULT_START
    end: str = DEFAULT_END
    chunk_days: int = 5
    month_halo_days: int = 2
    dt_hours: float = 1.0 / 3.0
    smooth_sigma_pr: float = 0.0
    thres_pr: float = 1.0
    min_time_pr: float = 4.0
    min_area_pr: float = 2500.0
    smooth_sigma_bt: float = 1.0
    thres_bt: float = 241.0
    min_time_bt: float = 4.0
    min_area_bt: float = 40000.0
    mcs_min_pr_major_axis_len: float = 100.0
    mcs_thres_pr: float = 1.0
    mcs_thres_peak_pr: float = 10.0
    mcs_thres_bt: float = 225.0
    mcs_min_area_bt: float = 40000.0
    mcs_min_time: float = 4.0
    connect_lon: bool = True

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def _fingerprint_for(self, keys: Iterable[str]) -> str:
        all_settings = asdict(self)
        payload = json.dumps({key: all_settings[key] for key in keys}, sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    @property
    def chunk_fingerprint(self) -> str:
        """Hash settings that affect raw chunk labels, excluding global end."""
        return self._fingerprint_for(
            [
                "experiment",
                "source_root",
                "start",
                "chunk_days",
                "dt_hours",
                "smooth_sigma_pr",
                "thres_pr",
                "smooth_sigma_bt",
                "thres_bt",
                "connect_lon",
            ]
        )

    @property
    def analysis_fingerprint(self) -> str:
        """Hash settings that affect final MCS masks, excluding global end."""
        return self._fingerprint_for(
            [
                "experiment",
                "source_root",
                "start",
                "chunk_days",
                "month_halo_days",
                "dt_hours",
                "smooth_sigma_pr",
                "thres_pr",
                "min_time_pr",
                "min_area_pr",
                "smooth_sigma_bt",
                "thres_bt",
                "min_time_bt",
                "min_area_bt",
                "mcs_min_pr_major_axis_len",
                "mcs_thres_pr",
                "mcs_thres_peak_pr",
                "mcs_thres_bt",
                "mcs_min_area_bt",
                "mcs_min_time",
                "connect_lon",
            ]
        )

    @property
    def config(self) -> MCSTrackingConfig:
        return MCSTrackingConfig(
            DT=self.dt_hours,
            smooth_sigma_pr=self.smooth_sigma_pr,
            thres_pr=self.thres_pr,
            min_time_pr=self.min_time_pr,
            min_area_pr=self.min_area_pr,
            smooth_sigma_bt=self.smooth_sigma_bt,
            thres_bt=self.thres_bt,
            min_time_bt=self.min_time_bt,
            min_area_bt=self.min_area_bt,
            MCS_min_pr_MajorAxLen=self.mcs_min_pr_major_axis_len,
            MCS_thres_pr=self.mcs_thres_pr,
            MCS_thres_peak_pr=self.mcs_thres_peak_pr,
            MCS_thres_bt=self.mcs_thres_bt,
            MCS_min_area_bt=self.mcs_min_area_bt,
            MCS_min_time=self.mcs_min_time,
            breakup_bt=False,
            connect_lon=self.connect_lon,
        )


def parse_day(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def all_days(settings: Settings) -> pd.DatetimeIndex:
    return pd.date_range(parse_day(settings.start), parse_day(settings.end), freq="D")


def chunk_bounds(settings: Settings, index: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = parse_day(settings.start) + pd.Timedelta(days=index * settings.chunk_days)
    end = min(start + pd.Timedelta(days=settings.chunk_days - 1), parse_day(settings.end))
    if start > parse_day(settings.end):
        raise IndexError(f"chunk index {index} is outside {settings.start}..{settings.end}")
    return start, end


def chunk_count(settings: Settings) -> int:
    days = len(all_days(settings))
    return (days + settings.chunk_days - 1) // settings.chunk_days


def month_count(settings: Settings) -> int:
    start = parse_day(settings.start).replace(day=1)
    end = parse_day(settings.end).replace(day=1)
    return len(pd.date_range(start, end, freq="MS"))


def month_from_index(settings: Settings, index: int) -> str:
    months = pd.date_range(parse_day(settings.start).replace(day=1), parse_day(settings.end), freq="MS")
    if index >= len(months):
        raise IndexError(f"month index {index} is outside {settings.start}..{settings.end}")
    return f"{months[index]:%Y%m}"


def input_file(settings: Settings, day: pd.Timestamp) -> Path:
    directory = Path(settings.source_root) / "PT20M_R02B08_hpz8_CDO" / f"{day:%Y}" / f"{day:%m}"
    pattern = f"{settings.experiment}_PT20M_R02B08_hpz8_CDO_pr_rlut_0p1deg_30S_30N_{day:%Y%m%d}.nc"
    path = directory / pattern
    if not path.is_file():
        matches = sorted(directory.glob(f"*_{day:%Y%m%d}.nc"))
        raise FileNotFoundError(f"missing {path}; found {len(matches)} dated files in {directory}")
    return path


def source_signature(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def chunk_label_path(settings: Settings, index: int) -> Path:
    return Path(settings.output_root) / "chunks" / f"chunk_{index:04d}_labels.nc"


def boundary_path(settings: Settings, index: int) -> Path:
    return Path(settings.output_root) / "boundaries" / f"chunk_{index:04d}_boundary.npz"


def chunk_manifest_path(settings: Settings, index: int) -> Path:
    return Path(settings.output_root) / "chunks" / f"chunk_{index:04d}_manifest.json"


def map_path(settings: Settings, index: int) -> Path:
    return Path(settings.output_root) / "global_maps" / f"chunk_{index:04d}_map.npz"


def maps_manifest_path(settings: Settings) -> Path:
    return Path(settings.output_root) / "global_maps" / "manifest.json"


def daily_mask_path(settings: Settings, day: pd.Timestamp) -> Path:
    return Path(settings.output_root) / "masks" / f"{day:%Y}" / f"mcs_mask_{day:%Y%m%d}.nc"


def daily_mask_manifest_path(settings: Settings, day: pd.Timestamp) -> Path:
    path = daily_mask_path(settings, day)
    return path.with_suffix(path.suffix + ".manifest.json")


def monthly_summary_path(settings: Settings, month: str) -> Path:
    return Path(settings.output_root) / "summaries" / f"monthly_tracks_{month}.csv"


def month_manifest_path(settings: Settings, month: str) -> Path:
    return Path(settings.output_root) / "summaries" / f"monthly_tracks_{month}.manifest.json"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_netcdf(path: Path, dataset: xr.Dataset, encoding: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.nc")
    dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding or {})
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp.npz", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def chunk_manifest(settings: Settings, index: int, files: list[Path], precip_max: int, cloud_max: int) -> dict:
    start, end = chunk_bounds(settings, index)
    return {
        "kind": "moaap20m_raw_chunk",
        "pipeline_version": PIPELINE_VERSION,
        "settings": settings.chunk_fingerprint,
        "global_settings": settings.fingerprint,
        "experiment": settings.experiment,
        "chunk_index": index,
        "start": f"{start:%F}",
        "end": f"{end:%F}",
        "files": [source_signature(path) for path in files],
        "precip_max_label": int(precip_max),
        "cloud_max_label": int(cloud_max),
    }


def expected_chunk_file_signatures(settings: Settings, index: int) -> list[dict[str, int | str]]:
    start, end = chunk_bounds(settings, index)
    return [source_signature(input_file(settings, day)) for day in pd.date_range(start, end, freq="D")]


def chunk_manifest_compatible(settings: Settings, index: int, manifest: dict | None = None) -> bool:
    manifest = read_json(chunk_manifest_path(settings, index)) if manifest is None else manifest
    if manifest is None:
        return False
    start, end = chunk_bounds(settings, index)
    required = {
        "kind": "moaap20m_raw_chunk",
        "pipeline_version": PIPELINE_VERSION,
        "experiment": settings.experiment,
        "chunk_index": index,
        "start": f"{start:%F}",
        "end": f"{end:%F}",
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        return False
    if manifest.get("files") != expected_chunk_file_signatures(settings, index):
        return False
    if manifest.get("settings") == settings.chunk_fingerprint:
        return True
    # Backward compatibility for chunks written before chunk-scoped settings
    # hashes existed. Date bounds and input signatures still have to match
    # exactly, so shortened pilot-end chunks are not reused after extension.
    return "global_settings" not in manifest


def valid_chunk(settings: Settings, index: int) -> bool:
    manifest = read_json(chunk_manifest_path(settings, index))
    if not chunk_label_path(settings, index).is_file() or not boundary_path(settings, index).is_file():
        return False
    if not chunk_manifest_compatible(settings, index, manifest):
        return False
    try:
        with xr.open_dataset(chunk_label_path(settings, index), decode_times=True) as ds:
            if not {"precip_objects", "cloud_objects"}.issubset(ds.data_vars):
                return False
            start, end = chunk_bounds(settings, index)
            if ds.sizes.get("time") != len(pd.date_range(start, end, freq="D")) * 72:
                return False
            return True
    except Exception:
        return False


def brightness_temperature(olr: xr.DataArray | np.ndarray) -> xr.DataArray | np.ndarray:
    aa, bb, sigma = 1.228, -1.106e-3, 5.670374419e-8
    flux_temperature = (np.abs(olr) / sigma) ** 0.25
    return (np.sqrt(aa**2 + 4.0 * bb * flux_temperature) - aa) / (2.0 * bb)


def open_daily_series(settings: Settings, days: Iterable[pd.Timestamp]) -> tuple[xr.Dataset, list[Path]]:
    loaded = []
    paths = []
    for day in days:
        path = input_file(settings, day)
        with xr.open_dataset(path, decode_times=True, cache=False) as raw:
            if not {"pr", "rlut"}.issubset(raw.data_vars):
                raise KeyError(f"{path} must contain pr and rlut")
            if raw.sizes.get("time") != 72:
                raise ValueError(f"{path} has {raw.sizes.get('time')} time steps; expected 72")
            loaded.append(raw[["pr", "rlut"]].load())
        paths.append(path)
    if not loaded:
        raise ValueError("no days selected")
    return xr.concat(loaded, dim="time"), paths


def lon_lat_2d(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    if "lon" not in ds.coords or "lat" not in ds.coords:
        raise KeyError("input dataset must have lon and lat coordinates")
    lon = ds["lon"].values
    lat = ds["lat"].values
    if lon.ndim == 1 and lat.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
    elif lon.ndim == 2 and lat.ndim == 2:
        lon2d, lat2d = lon, lat
    else:
        raise ValueError("lon/lat coordinates must both be 1-D or both be 2-D")
    return lon2d, lat2d


def label_raw_threshold_objects(
    data: np.ndarray,
    threshold: float,
    threshold_test: Callable[[np.ndarray, float], np.ndarray],
    smooth_sigma: float,
    connect_lon: bool,
) -> np.ndarray:
    smoothed = gaussian_filter(data, sigma=(0, smooth_sigma, smooth_sigma))
    mask = threshold_test(smoothed, threshold)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    if connect_lon:
        labels = ConnectLon(labels)
        labels = compact_labels(labels)[0]
    return labels.astype(np.int32, copy=False)


def compact_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.unique(labels)
    values = values[values > 0]
    compact = np.zeros_like(labels, dtype=np.int32)
    if values.size == 0:
        return compact, np.zeros(1, dtype=np.int64)
    lookup = np.zeros(int(values.max()) + 1, dtype=np.int32)
    lookup[values] = np.arange(1, len(values) + 1, dtype=np.int32)
    compact = lookup[labels]
    compact_to_old = np.zeros(len(values) + 1, dtype=np.int64)
    compact_to_old[1:] = values.astype(np.int64)
    return compact, compact_to_old


def run_chunk(settings: Settings, index: int, force: bool = False) -> Path:
    if not force and valid_chunk(settings, index):
        LOG.info("chunk exists: %s", chunk_label_path(settings, index))
        return chunk_label_path(settings, index)

    start, end = chunk_bounds(settings, index)
    days = pd.date_range(start, end, freq="D")
    ds, files = open_daily_series(settings, days)
    cfg = settings.config

    pr = (ds["pr"].astype("float32") * np.float32(3600.0)).values
    tb = brightness_temperature(ds["rlut"].astype("float32")).astype("float32").values

    precip = label_raw_threshold_objects(
        pr,
        threshold=cfg.thres_pr * cfg.DT,
        threshold_test=lambda values, threshold: values >= threshold,
        smooth_sigma=cfg.smooth_sigma_pr,
        connect_lon=cfg.connect_lon if cfg.connect_lon is not None else False,
    )
    cloud = label_raw_threshold_objects(
        tb,
        threshold=cfg.thres_bt,
        threshold_test=lambda values, threshold: values <= threshold,
        smooth_sigma=cfg.smooth_sigma_bt,
        connect_lon=cfg.connect_lon if cfg.connect_lon is not None else False,
    )

    output = xr.Dataset(
        {
            "precip_objects": (("time", "lat", "lon"), precip),
            "cloud_objects": (("time", "lat", "lon"), cloud),
        },
        coords={"time": ds["time"].values, "lat": ds["lat"].values, "lon": ds["lon"].values},
        attrs={
            "pipeline_version": PIPELINE_VERSION,
            "settings_hash": settings.chunk_fingerprint,
            "global_settings_hash": settings.fingerprint,
            "experiment": settings.experiment,
            "chunk_index": index,
            "note": "Raw threshold-connected objects; area/lifetime filters are applied after stitching.",
        },
    )
    encoding = {
        name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "int32"}
        for name in output.data_vars
    }
    atomic_netcdf(chunk_label_path(settings, index), output, encoding)
    atomic_npz(
        boundary_path(settings, index),
        precip_first=precip[0],
        precip_last=precip[-1],
        cloud_first=cloud[0],
        cloud_last=cloud[-1],
    )
    manifest = chunk_manifest(settings, index, files, int(precip.max()), int(cloud.max()))
    atomic_json(chunk_manifest_path(settings, index), manifest)
    LOG.info("wrote chunk %04d: %s", index, chunk_label_path(settings, index))
    return chunk_label_path(settings, index)


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = int(parent[item])
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def boundary_pairs(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    pairs = []
    nlat = left.shape[0]
    for dy in (-1, 0, 1):
        if dy < 0:
            left_y = slice(1, nlat)
            right_y = slice(0, nlat - 1)
        elif dy > 0:
            left_y = slice(0, nlat - 1)
            right_y = slice(1, nlat)
        else:
            left_y = slice(0, nlat)
            right_y = slice(0, nlat)
        left_part = left[left_y]
        for dx in (-1, 0, 1):
            right_part = np.roll(right[right_y], shift=dx, axis=1)
            valid = (left_part > 0) & (right_part > 0)
            if np.any(valid):
                pairs.append(np.column_stack([left_part[valid], right_part[valid]]))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.vstack(pairs).astype(np.int64), axis=0)


def require_chunk_manifests(settings: Settings, through_index: int | None = None) -> list[dict]:
    total = chunk_count(settings) if through_index is None else through_index + 1
    manifests = []
    missing = []
    for index in range(total):
        manifest = read_json(chunk_manifest_path(settings, index))
        if not chunk_manifest_compatible(settings, index, manifest):
            missing.append(index)
        else:
            manifests.append(manifest)
    if missing:
        preview = ", ".join(str(i) for i in missing[:10])
        raise FileNotFoundError(f"missing or stale chunk manifests: {preview}")
    return manifests


def maps_fingerprint(manifests: list[dict]) -> str:
    payload = [
        {
            "chunk_index": item["chunk_index"],
            "start": item["start"],
            "end": item["end"],
            "files": item["files"],
            "precip_max_label": item["precip_max_label"],
            "cloud_max_label": item["cloud_max_label"],
        }
        for item in manifests
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_one_kind_maps(settings: Settings, manifests: list[dict], kind: str) -> tuple[list[np.ndarray], int]:
    max_key = f"{kind}_max_label"
    maxima = [int(item[max_key]) for item in manifests]
    offsets = np.zeros(len(maxima), dtype=np.int64)
    cursor = 1
    for index, maximum in enumerate(maxima):
        offsets[index] = cursor
        cursor += maximum + 1
    uf = UnionFind(cursor + 1)

    for index in range(len(manifests) - 1):
        with np.load(boundary_path(settings, index)) as left_npz, np.load(boundary_path(settings, index + 1)) as right_npz:
            pairs = boundary_pairs(left_npz[f"{kind}_last"], right_npz[f"{kind}_first"])
        for left_label, right_label in pairs:
            uf.union(int(offsets[index] + left_label), int(offsets[index + 1] + right_label))

    root_to_global: dict[int, int] = {}
    maps = []
    next_global = 1
    for index, maximum in enumerate(maxima):
        local_to_global = np.zeros(maximum + 1, dtype=np.int32)
        for local_label in range(1, maximum + 1):
            root = uf.find(int(offsets[index] + local_label))
            global_id = root_to_global.get(root)
            if global_id is None:
                global_id = next_global
                root_to_global[root] = global_id
                next_global += 1
            local_to_global[local_label] = global_id
        maps.append(local_to_global)
    return maps, next_global - 1


def build_maps(settings: Settings, through_index: int | None = None, force: bool = False) -> Path:
    manifests = require_chunk_manifests(settings, through_index)
    expected = {
        "kind": "moaap20m_global_maps",
        "pipeline_version": PIPELINE_VERSION,
        "settings": maps_fingerprint(manifests),
        "chunk_count": len(manifests),
    }
    existing = read_json(maps_manifest_path(settings))
    if not force and existing is not None and all(existing.get(k) == v for k, v in expected.items()):
        if all(map_path(settings, index).is_file() for index in range(len(manifests))):
            LOG.info("global maps already exist through chunk %04d", len(manifests) - 1)
            return maps_manifest_path(settings)

    precip_maps, precip_count = build_one_kind_maps(settings, manifests, "precip")
    cloud_maps, cloud_count = build_one_kind_maps(settings, manifests, "cloud")
    for index, (precip_map, cloud_map) in enumerate(zip(precip_maps, cloud_maps)):
        atomic_npz(map_path(settings, index), precip=precip_map, cloud=cloud_map)

    payload = dict(expected)
    payload.update(
        {
            "last_chunk": len(manifests) - 1,
            "global_precip_objects": int(precip_count),
            "global_cloud_objects": int(cloud_count),
        }
    )
    atomic_json(maps_manifest_path(settings), payload)
    LOG.info("wrote stitched global maps through chunk %04d", len(manifests) - 1)
    return maps_manifest_path(settings)


def chunks_overlapping(settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    indices = []
    for index in range(chunk_count(settings)):
        chunk_start, chunk_end = chunk_bounds(settings, index)
        if chunk_start <= end and chunk_end >= start:
            indices.append(index)
    return indices


def load_global_labels(settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> xr.Dataset:
    datasets = []
    for index in chunks_overlapping(settings, start, end):
        labels_path = chunk_label_path(settings, index)
        with np.load(map_path(settings, index)) as maps:
            precip_map = maps["precip"]
            cloud_map = maps["cloud"]
        with xr.open_dataset(labels_path, decode_times=True) as ds:
            subset = ds.sel(time=slice(start, end)).load()
        if subset.sizes.get("time", 0) == 0:
            continue
        subset["precip_objects"] = (
            subset["precip_objects"].dims,
            precip_map[subset["precip_objects"].values],
        )
        subset["cloud_objects"] = (
            subset["cloud_objects"].dims,
            cloud_map[subset["cloud_objects"].values],
        )
        datasets.append(subset)
    if not datasets:
        raise ValueError(f"no chunk labels overlap {start:%F}..{end:%F}")
    combined = xr.concat(datasets, dim="time").sortby("time")
    _, unique_index = np.unique(combined["time"].values, return_index=True)
    return combined.isel(time=np.sort(unique_index))


def open_pr_tb(settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> xr.Dataset:
    ds, _ = open_daily_series(settings, pd.date_range(start, end, freq="D"))
    tb = brightness_temperature(ds["rlut"].astype("float32")).astype("float32")
    out = xr.Dataset(
        {"pr_mm_h": ds["pr"].astype("float32") * np.float32(3600.0), "tb": tb},
        coords=ds.coords,
    )
    return out


def filter_labels_keep_ids(labels: np.ndarray, area: np.ndarray, min_area_km2: float, min_time_h: float, dt_h: float) -> np.ndarray:
    object_slices = ndimage.find_objects(labels)
    selected = np.zeros(labels.shape, dtype=np.int32)
    window_length = max(1, int(min_time_h / dt_h))
    min_area_m2 = min_area_km2 * 1000.0**2
    for object_index, object_slice in enumerate(object_slices):
        if object_slice is None:
            continue
        label_id = object_index + 1
        block = labels[object_slice]
        if block.shape[0] < window_length:
            continue
        spatial_area = area[object_slice[1:]]
        areas = np.array(
            [np.sum(spatial_area[block[timestep] == label_id]) for timestep in range(block.shape[0])]
        )
        enough = areas >= min_area_m2
        if len(enough) >= window_length and np.max(np.convolve(enough, np.ones(window_length), mode="valid")) == window_length:
            selected_block = selected[object_slice]
            selected_block[block == label_id] = label_id
            selected[object_slice] = selected_block
    return selected


def to_compact_global(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    compact, compact_to_global = compact_labels(labels)
    return compact, compact_to_global


def map_compact_mcs_to_global(mcs_compact: np.ndarray, compact_to_global: np.ndarray) -> np.ndarray:
    result = np.zeros(mcs_compact.shape, dtype=np.int32)
    labels = np.unique(mcs_compact)
    labels = labels[labels > 0]
    for label in labels:
        result[mcs_compact == label] = int(compact_to_global[label])
    return result


def write_daily_masks(settings: Settings, mcs_global: xr.DataArray, month: str, manifest_base: dict) -> None:
    month_start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    month_end = month_start + pd.offsets.MonthEnd(0)
    core_days = pd.date_range(max(month_start, parse_day(settings.start)), min(month_end, parse_day(settings.end)), freq="D")
    for day in core_days:
        daily = mcs_global.sel(time=slice(day, day + pd.Timedelta(hours=23, minutes=59)))
        path = daily_mask_path(settings, day)
        ds_out = xr.Dataset(
            {"mcs_mask": daily.astype("int32")},
            attrs={
                "pipeline_version": PIPELINE_VERSION,
                "settings_hash": settings.analysis_fingerprint,
                "global_settings_hash": settings.fingerprint,
                "experiment": settings.experiment,
                "month": month,
                "provisional": "true",
                "note": "IDs are stitched global precipitation-object IDs; rerun later to refresh edge-provisional tracks.",
            },
        )
        encoding = {"mcs_mask": {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "int32"}}
        atomic_netcdf(path, ds_out, encoding)
        atomic_json(path.with_suffix(path.suffix + ".manifest.json"), {**manifest_base, "date": f"{day:%F}"})


def write_one_daily_mask(settings: Settings, day: pd.Timestamp, mcs_global: xr.DataArray, month: str, manifest: dict) -> None:
    path = daily_mask_path(settings, day)
    ds_out = xr.Dataset(
        {"mcs_mask": mcs_global.astype("int32")},
        attrs={
            "pipeline_version": PIPELINE_VERSION,
            "settings_hash": settings.analysis_fingerprint,
            "global_settings_hash": settings.fingerprint,
            "experiment": settings.experiment,
            "month": month,
            "provisional": "true",
            "note": "IDs are stitched global precipitation-object IDs; daily finalizer uses a bounded time halo.",
        },
    )
    encoding = {"mcs_mask": {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "int32"}}
    atomic_netcdf(path, ds_out, encoding)
    atomic_json(daily_mask_manifest_path(settings, day), manifest)


def valid_daily_mask(settings: Settings, day: pd.Timestamp, expected_manifest: dict) -> bool:
    path = daily_mask_path(settings, day)
    if not path.is_file():
        return False
    manifest = read_json(daily_mask_manifest_path(settings, day))
    if manifest is None:
        return False
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            return False
    try:
        with xr.open_dataset(path, decode_times=True) as ds:
            if "mcs_mask" not in ds.data_vars:
                return False
            if ds.attrs.get("settings_hash") != settings.analysis_fingerprint:
                return False
            if ds.attrs.get("pipeline_version") != PIPELINE_VERSION:
                return False
            if ds.sizes.get("time", 0) == 0:
                return False
    except Exception:
        return False
    return True


def update_summary_from_daily_mask(
    settings: Settings,
    day: pd.Timestamp,
    summary: dict[int, dict],
    dt_hours: float,
) -> None:
    path = daily_mask_path(settings, day)
    with xr.open_dataset(path, decode_times=True) as ds:
        core_mcs = ds["mcs_mask"].load()

    fields = open_pr_tb(settings, day, day)
    fields = fields.sel(time=core_mcs["time"])
    lon2d, lat2d = lon_lat_2d(fields)
    _, _, area, _ = calc_grid_distance_area(lon2d, lat2d)
    area[area < 0] = 0
    update_summary_stats(summary, core_mcs, fields["pr_mm_h"], fields["tb"], area, dt_hours)


def update_summary_stats(
    summary: dict[int, dict],
    mcs_global: xr.DataArray,
    pr_core: xr.DataArray,
    tb_core: xr.DataArray,
    area: np.ndarray,
    dt_hours: float,
) -> None:
    compact, compact_to_global = compact_labels(mcs_global.values)
    object_slices = ndimage.find_objects(compact)
    times = mcs_global["time"].values
    pr_values = pr_core.values
    tb_values = tb_core.values
    for object_index, object_slice in enumerate(object_slices):
        if object_slice is None:
            continue
        compact_id = object_index + 1
        global_id = int(compact_to_global[compact_id])
        block = compact[object_slice]
        mask = block == compact_id
        frame_has = mask.reshape(mask.shape[0], -1).any(axis=1)
        if not np.any(frame_has):
            continue

        with np.errstate(all="ignore"):
            max_pr = float(np.max(pr_values[object_slice][mask]))
            min_tb = float(np.min(tb_values[object_slice][mask]))
        spatial_area = area[object_slice[1:]]
        areas = np.array([np.sum(spatial_area[mask[timestep]]) for timestep in range(mask.shape[0])])
        time_values = times[object_slice[0]]
        first_time = pd.Timestamp(time_values[np.where(frame_has)[0][0]])
        last_time = pd.Timestamp(time_values[np.where(frame_has)[0][-1]])

        row = summary.setdefault(
            global_id,
            {
                "global_track_id": global_id,
                "start_time": first_time,
                "end_time": last_time,
                "duration_h": 0.0,
                "max_pr_mm_h": max_pr,
                "min_tb_K": min_tb,
                "max_area_km2": 0.0,
                "mcs_flag": 1,
                "provisional": 1,
            },
        )
        row["start_time"] = min(row["start_time"], first_time)
        row["end_time"] = max(row["end_time"], last_time)
        row["duration_h"] += float(np.sum(frame_has) * dt_hours)
        row["max_pr_mm_h"] = max(float(row["max_pr_mm_h"]), max_pr)
        row["min_tb_K"] = min(float(row["min_tb_K"]), min_tb)
        row["max_area_km2"] = max(float(row["max_area_km2"]), float(np.max(areas) / 1000.0**2))


def write_month_summary_rows(settings: Settings, month: str, summary: dict[int, dict], manifest_base: dict) -> None:
    path = monthly_summary_path(settings, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fieldnames = [
        "global_track_id",
        "start_time",
        "end_time",
        "duration_h",
        "max_pr_mm_h",
        "min_tb_K",
        "max_area_km2",
        "mcs_flag",
        "provisional",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for global_id in sorted(summary):
            row = dict(summary[global_id])
            row["start_time"] = str(row["start_time"])
            row["end_time"] = str(row["end_time"])
            writer.writerow(row)
    os.replace(temporary, path)
    atomic_json(month_manifest_path(settings, month), {**manifest_base, "tracks": len(summary)})


def write_month_summary(
    settings: Settings,
    month: str,
    mcs_global: xr.DataArray,
    pr_core: xr.DataArray,
    tb_core: xr.DataArray,
    area: np.ndarray,
    manifest_base: dict,
) -> None:
    compact, compact_to_global = compact_labels(mcs_global.values)
    object_slices = ndimage.find_objects(compact)
    rows = []
    times = mcs_global["time"].values
    pr_values = pr_core.values
    tb_values = tb_core.values
    for object_index, object_slice in enumerate(object_slices):
        if object_slice is None:
            continue
        compact_id = object_index + 1
        global_id = int(compact_to_global[compact_id])
        block = compact[object_slice]
        mask = block == compact_id
        frame_has = mask.reshape(mask.shape[0], -1).any(axis=1)
        if not np.any(frame_has):
            continue
        with np.errstate(all="ignore"):
            max_pr = float(np.max(pr_values[object_slice][mask]))
            min_tb = float(np.min(tb_values[object_slice][mask]))
        spatial_area = area[object_slice[1:]]
        areas = np.array([np.sum(spatial_area[mask[timestep]]) for timestep in range(mask.shape[0])])
        time_values = times[object_slice[0]]
        rows.append(
            {
                "global_track_id": global_id,
                "start_time": str(pd.Timestamp(time_values[np.where(frame_has)[0][0]])),
                "end_time": str(pd.Timestamp(time_values[np.where(frame_has)[0][-1]])),
                "duration_h": float(np.sum(frame_has) * settings.dt_hours),
                "max_pr_mm_h": max_pr,
                "min_tb_K": min_tb,
                "max_area_km2": float(np.max(areas) / 1000.0**2),
                "mcs_flag": 1,
                "provisional": 1,
            }
        )

    path = monthly_summary_path(settings, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fieldnames = [
        "global_track_id",
        "start_time",
        "end_time",
        "duration_h",
        "max_pr_mm_h",
        "min_tb_K",
        "max_area_km2",
        "mcs_flag",
        "provisional",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    atomic_json(month_manifest_path(settings, month), {**manifest_base, "tracks": len(rows)})


def finalize_month(settings: Settings, month: str, force_maps: bool = False) -> None:
    month_start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    month_end = month_start + pd.offsets.MonthEnd(0)
    core_start = max(month_start, parse_day(settings.start))
    core_end = min(month_end, parse_day(settings.end))
    full_analysis_start = max(core_start - pd.Timedelta(days=settings.month_halo_days), parse_day(settings.start))
    full_analysis_end = min(core_end + pd.Timedelta(days=settings.month_halo_days), parse_day(settings.end))
    through_index = max(chunks_overlapping(settings, full_analysis_start, full_analysis_end))
    build_maps(settings, through_index=through_index, force=force_maps)

    manifest_base = {
        "kind": "moaap20m_monthly_mcs",
        "pipeline_version": PIPELINE_VERSION,
        "settings": settings.analysis_fingerprint,
        "global_settings": settings.fingerprint,
        "experiment": settings.experiment,
        "month": month,
        "analysis_start": f"{full_analysis_start:%F}",
        "analysis_end": f"{full_analysis_end:%F}",
        "month_halo_days": settings.month_halo_days,
        "finalize_mode": "daily_window",
    }
    summary: dict[int, dict] = {}
    cfg = settings.config
    core_days = pd.date_range(core_start, core_end, freq="D")

    for day in core_days:
        analysis_start = max(day - pd.Timedelta(days=settings.month_halo_days), parse_day(settings.start))
        analysis_end = min(day + pd.Timedelta(days=settings.month_halo_days), parse_day(settings.end))
        day_manifest = {
            **manifest_base,
            "date": f"{day:%F}",
            "daily_analysis_start": f"{analysis_start:%F}",
            "daily_analysis_end": f"{analysis_end:%F}",
        }
        if valid_daily_mask(settings, day, day_manifest):
            LOG.info("reusing existing daily mask for %s", f"{day:%F}")
            update_summary_from_daily_mask(settings, day, summary, cfg.DT)
            continue

        LOG.info("finalizing %s with analysis window %s..%s", f"{day:%F}", f"{analysis_start:%F}", f"{analysis_end:%F}")

        labels = load_global_labels(settings, analysis_start, analysis_end)
        fields = open_pr_tb(settings, analysis_start, analysis_end)
        fields = fields.sel(time=labels["time"])
        lon2d, lat2d = lon_lat_2d(fields)
        _, _, area, _ = calc_grid_distance_area(lon2d, lat2d)
        area[area < 0] = 0

        precip_compact, precip_compact_to_global = to_compact_global(labels["precip_objects"].values)
        cloud_compact, _ = to_compact_global(labels["cloud_objects"].values)
        precip_filtered = filter_labels_keep_ids(
            precip_compact, area, cfg.min_area_pr, cfg.min_time_pr, cfg.DT
        )
        cloud_filtered = filter_labels_keep_ids(
            cloud_compact, area, cfg.min_area_bt, cfg.min_time_bt, cfg.DT
        )
        mcs_compact = _select_mcs_precipitation_objects(
            pr=fields["pr_mm_h"].values,
            tb=fields["tb"].values,
            precip_objects=precip_filtered,
            cloud_objects=cloud_filtered,
            area=area,
            cfg=cfg,
        )
        mcs_global_values = map_compact_mcs_to_global(mcs_compact, precip_compact_to_global)
        mcs_global = xr.DataArray(
            mcs_global_values,
            dims=("time", "lat", "lon"),
            coords={"time": labels["time"].values, "lat": labels["lat"].values, "lon": labels["lon"].values},
            name="mcs_mask",
        )
        core_mcs = mcs_global.sel(time=slice(day, day + pd.Timedelta(hours=23, minutes=59)))
        core_fields = fields.sel(time=core_mcs["time"])
        write_one_daily_mask(settings, day, core_mcs, month, day_manifest)
        update_summary_stats(summary, core_mcs, core_fields["pr_mm_h"], core_fields["tb"], area, cfg.DT)

        del labels, fields, precip_compact, cloud_compact, precip_filtered, cloud_filtered
        del mcs_compact, mcs_global_values, mcs_global, core_mcs, core_fields

    write_month_summary_rows(settings, month, summary, manifest_base)
    LOG.info("finalized %s into %s", month, Path(settings.output_root))


def plan(settings: Settings) -> None:
    print(json.dumps(
        {
            "experiment": settings.experiment,
            "source_root": settings.source_root,
            "output_root": settings.output_root,
            "start": settings.start,
            "end": settings.end,
            "chunk_days": settings.chunk_days,
            "chunk_count": chunk_count(settings),
            "chunk_array": f"0-{chunk_count(settings) - 1}",
            "month_count": month_count(settings),
            "month_array": f"0-{month_count(settings) - 1}",
            "settings_hash": settings.fingerprint,
            "chunk_settings_hash": settings.chunk_fingerprint,
            "analysis_settings_hash": settings.analysis_fingerprint,
        },
        indent=2,
        sort_keys=True,
    ))


def self_test() -> None:
    left = np.zeros((4, 6), dtype=np.int32)
    right = np.zeros((4, 6), dtype=np.int32)
    left[1, -1] = 7
    right[1, 0] = 9
    left[2, 2] = 11
    right[3, 3] = 13
    pairs = {tuple(pair) for pair in boundary_pairs(left, right)}
    assert (7, 9) in pairs, "periodic longitude edge pair was not stitched"
    assert (11, 13) in pairs, "diagonal 3x3 boundary pair was not stitched"

    labels = np.array([[0, 5, 5], [8, 0, 5]], dtype=np.int32)
    compact, mapping = compact_labels(labels)
    assert compact.max() == 2
    assert mapping.tolist() == [0, 5, 8]
    assert compact.tolist() == [[0, 1, 1], [2, 0, 1]]
    print("self-test ok")


def make_settings(args: argparse.Namespace) -> Settings:
    experiment = args.experiment.lower()
    source_root = Path(args.source_root) if args.source_root else DEFAULT_SOURCE_PARENT / experiment
    output_root = Path(args.output_root) if args.output_root else DEFAULT_OUTPUT_PARENT / experiment
    return Settings(
        experiment=experiment,
        source_root=str(source_root),
        output_root=str(output_root),
        start=args.start,
        end=args.end,
        chunk_days=args.chunk_days,
        month_halo_days=args.month_halo_days,
        dt_hours=args.dt_hours,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("cntl", "p4k"), default=os.environ.get("EXPERIMENT", "cntl"))
    parser.add_argument("--source-root", default=os.environ.get("SOURCE_ROOT"))
    parser.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT"))
    parser.add_argument("--start", default=os.environ.get("START", DEFAULT_START))
    parser.add_argument("--end", default=os.environ.get("END", DEFAULT_END))
    parser.add_argument("--chunk-days", type=int, default=int(os.environ.get("CHUNK_DAYS", "5")))
    parser.add_argument("--month-halo-days", type=int, default=int(os.environ.get("MONTH_HALO_DAYS", "2")))
    parser.add_argument("--dt-hours", type=float, default=float(os.environ.get("DT_HOURS", str(1.0 / 3.0))))
    parser.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("plan")
    subparsers.add_parser("self-test")

    chunk_parser = subparsers.add_parser("run-chunk")
    chunk_group = chunk_parser.add_mutually_exclusive_group(required=True)
    chunk_group.add_argument("--chunk-index", type=int)
    chunk_group.add_argument("--date")
    chunk_parser.add_argument("--force", action="store_true")

    build_parser_ = subparsers.add_parser("build-maps")
    build_parser_.add_argument("--through-chunk-index", type=int)
    build_parser_.add_argument("--force", action="store_true")

    month_parser = subparsers.add_parser("finalize-month")
    month_group = month_parser.add_mutually_exclusive_group(required=True)
    month_group.add_argument("--month", help="YYYYMM")
    month_group.add_argument("--month-index", type=int)
    month_parser.add_argument("--force-maps", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    settings = make_settings(args)

    if args.command == "plan":
        plan(settings)
    elif args.command == "self-test":
        self_test()
    elif args.command == "run-chunk":
        if args.chunk_index is not None:
            index = args.chunk_index
        else:
            day = parse_day(args.date)
            index = int((day - parse_day(settings.start)).days) // settings.chunk_days
        run_chunk(settings, index, force=args.force)
    elif args.command == "build-maps":
        build_maps(settings, through_index=args.through_chunk_index, force=args.force)
    elif args.command == "finalize-month":
        month = args.month if args.month is not None else month_from_index(settings, args.month_index)
        finalize_month(settings, month, force_maps=args.force_maps)
    else:
        parser.error(f"unknown command {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
