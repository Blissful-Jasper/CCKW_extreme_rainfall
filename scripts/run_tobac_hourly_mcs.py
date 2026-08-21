#!/usr/bin/env python3
"""Resumable hourly Tobac MCS tracking for ICON C5 CNTL lat-lon inputs.

The input files are daily containers with 72 PT20M samples.  This program
resamples each file *in memory* to 24 hourly means, derives brightness
temperature from OLR, and never modifies the input tree.  It is deliberately
split into restart-safe daily detection and monthly linking/segmentation steps
so that Slurm jobs can safely end at the eight-hour wall-time limit.

Examples
--------
python run_tobac_hourly_mcs.py detect-day --date 1980-01-01
python run_tobac_hourly_mcs.py run-month --month 198001 --detect-missing
python run_tobac_hourly_mcs.py stitch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr


LOG = logging.getLogger("tobac_hourly_mcs")
PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
DEFAULT_INPUT = PROJECT / "data/mcs_tracking_inputs_0p1deg_tropics_cdo_daily/cntl"
DEFAULT_OUTPUT = PROJECT / "data/mcs_tracking/tobac_hourly_cntl"
START = pd.Timestamp("1980-01-01")
END = pd.Timestamp("1993-12-31")
FEATURE_STRIDE = 100_000  # max daily feature count; keeps IDs signed-int32 safe
PIPELINE_VERSION = "1.0.0"


@dataclass(frozen=True)
class Settings:
    source_root: str
    output_root: str
    start: str
    end: str
    grid_step: float = 0.1
    dxy_m: float = 11_100.0
    feature_thresholds: tuple[float, ...] = (241.0, 233.0, 225.0)
    segmentation_threshold: float = 241.0
    cold_core_threshold: float = 225.0
    min_distance_m: float = 44_400.0
    # At hourly cadence, 30 m s-1 gives a 108 km maximum displacement.  The
    # notebook's 50 m s-1 was used with 20-minute data (45 km displacement)
    # and creates overly dense candidate networks on this 0.1-degree grid.
    max_speed_m_s: float = 30.0
    # TrackPy defaults to a small subnet limit.  Tropical convective scenes can
    # have more nearby candidates even with the physically tighter speed cap.
    link_subnetwork_size: int = 100
    area_threshold_m2: float = 4.0e10
    rain_threshold_mm_h: float = 10.0
    rain_volume_threshold_kg_h: float = 2.0e10
    min_hours: int = 4
    halo_hours: int = 48

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def parse_timestamp(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def month_days(month: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    return pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D")


def date_range(settings: Settings) -> pd.DatetimeIndex:
    return pd.date_range(parse_timestamp(settings.start), parse_timestamp(settings.end), freq="D")


def input_file(settings: Settings, day: pd.Timestamp) -> Path:
    directory = Path(settings.source_root) / "PT20M_R02B08_hpz8_CDO" / f"{day:%Y}" / f"{day:%m}"
    matches = sorted(directory.glob(f"cntl_*_{day:%Y%m%d}.nc"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one CNTL input for {day:%F} under {directory}; found {len(matches)}")
    return matches[0]


def source_signature(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_manifest(path: Path) -> dict | None:
    try:
        return json.loads(manifest_path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def table_path(settings: Settings, day: pd.Timestamp) -> Path:
    return Path(settings.output_root) / "features" / f"{day:%Y}" / f"features_{day:%Y%m%d}.pkl.gz"


def atomic_table(path: Path, frame: pd.DataFrame, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    frame.to_pickle(temporary, compression="gzip")
    os.replace(temporary, path)
    atomic_json(manifest_path(path), manifest)


def valid_table(path: Path, expected: dict) -> bool:
    manifest = read_manifest(path)
    if not path.is_file() or manifest is None or any(manifest.get(k) != v for k, v in expected.items()):
        return False
    try:
        pd.read_pickle(path, compression="gzip")
    except Exception:  # corrupted checkpoint must be regenerated
        return False
    return True


def atomic_netcdf(path: Path, dataset: xr.Dataset, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.nc")
    encoding = {
        name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "int32"}
        for name in dataset.data_vars
        if np.issubdtype(dataset[name].dtype, np.integer)
    }
    dataset.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    os.replace(temporary, path)
    atomic_json(manifest_path(path), manifest)


def valid_mask(path: Path, expected: dict) -> bool:
    manifest = read_manifest(path)
    if not path.is_file() or manifest is None or any(manifest.get(k) != v for k, v in expected.items()):
        return False
    try:
        with xr.open_dataset(path, decode_times=True) as ds:
            return "mask" in ds and ds.sizes.get("time") == 24 and {"lat", "lon"}.issubset(ds.dims)
    except Exception:
        return False


def open_hourly(settings: Settings, day: pd.Timestamp) -> tuple[xr.Dataset, Path]:
    """Read one PT20M file and return its 24 hourly means.

    The mean is correct for both OLR and precipitation *rate*.  The conversion
    from kg m-2 s-1 to mm h-1 is made separately after resampling.
    """
    path = input_file(settings, day)
    with xr.open_dataset(path, chunks={"time": 24}, cache=False) as raw:
        if not {"pr", "rlut"}.issubset(raw.data_vars):
            raise KeyError(f"{path} must contain pr and rlut")
        if raw.sizes.get("time") != 72:
            raise ValueError(f"{path} has {raw.sizes.get('time')} samples; expected 72 PT20M samples")
        delta = raw.time.diff("time").values
        if len(delta) != 71 or not np.all(delta == np.timedelta64(20, "m")):
            raise ValueError(f"{path} does not have regular 20-minute timestamps")
        hourly = raw[["pr", "rlut"]].resample(time="1h").mean(keep_attrs=True).load()
    if hourly.sizes.get("time") != 24:
        raise ValueError(f"Resampling {path} yielded {hourly.sizes.get('time')} hours, expected 24")
    hourly["pr_mm_h"] = hourly["pr"] * 3600.0
    hourly["pr_mm_h"].attrs.update({"units": "mm h-1", "long_name": "hourly mean precipitation rate"})
    return hourly, path


def brightness_temperature(olr: xr.DataArray) -> xr.DataArray:
    """Effective IR brightness temperature from outgoing long-wave radiation."""
    aa, bb, sigma = 1.228, -1.106e-3, 5.670374419e-8
    flux_temperature = (np.abs(olr) / sigma) ** 0.25
    tb = (np.sqrt(aa**2 + 4.0 * bb * flux_temperature) - aa) / (2.0 * bb)
    tb.name = "tb"
    tb.attrs.update({"units": "K", "long_name": "brightness temperature derived from rlut"})
    return tb


def feature_offset(day: pd.Timestamp, settings: Settings) -> int:
    return int((day - parse_timestamp(settings.start)).days) * FEATURE_STRIDE


def feature_manifest(settings: Settings, day: pd.Timestamp, source: Path) -> dict:
    return {
        "kind": "hourly_tobac_features",
        "pipeline_version": PIPELINE_VERSION,
        "date": f"{day:%F}",
        "settings": settings.fingerprint,
        "source": source_signature(source),
        "hours": 24,
    }


def detect_day(settings: Settings, day: pd.Timestamp, force: bool = False) -> Path:
    """Detect features in one daily file and publish an atomic checkpoint."""
    output = table_path(settings, day)
    source = input_file(settings, day)
    expected = feature_manifest(settings, day, source)
    if not force and valid_table(output, expected):
        LOG.info("feature checkpoint exists: %s", output)
        return output

    import tobac

    hourly, source = open_hourly(settings, day)
    tb = brightness_temperature(hourly["rlut"])
    # One input day is the largest data unit held in memory.  Tobac sees the
    # 24 hourly frames together so its native frame/time bookkeeping remains
    # intact, while the job never loads a month of gridded fields.
    features = tobac.feature_detection_multithreshold(
        tb,
        dxy=settings.dxy_m,
        threshold=list(settings.feature_thresholds),
        target="minimum",
        min_distance=settings.min_distance_m,
        PBC_flag="hdim_2",
        feature_number_start=1,
    )
    if features.empty:
        features = pd.DataFrame(columns=["feature", "frame", "time", "hdim_1", "hdim_2"])
    if not features.empty:
        if int(features["feature"].max()) >= FEATURE_STRIDE:
            raise RuntimeError(f"Too many daily features ({features['feature'].max()}); increase FEATURE_STRIDE")
        features["feature"] = features["feature"].astype("int64") + feature_offset(day, settings)
        features["source_date"] = f"{day:%F}"
    atomic_table(output, features, expected)
    LOG.info("detected %d features for %s", len(features), day.date())
    return output


def month_path(settings: Settings, month: str, name: str) -> Path:
    return Path(settings.output_root) / "months" / month / name


def days_with_halo(settings: Settings, month: str) -> pd.DatetimeIndex:
    core = month_days(month)
    first = max(core[0] - pd.Timedelta(hours=settings.halo_hours), parse_timestamp(settings.start))
    last = min(core[-1] + pd.Timedelta(hours=settings.halo_hours), parse_timestamp(settings.end))
    return pd.date_range(first, last, freq="D")


def load_features(settings: Settings, days: Iterable[pd.Timestamp], detect_missing: bool) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for day in days:
        path = table_path(settings, day)
        if not path.exists():
            if not detect_missing:
                raise FileNotFoundError(f"Missing daily feature checkpoint: {path}")
            detect_day(settings, day)
        tables.append(pd.read_pickle(path, compression="gzip"))
    if not tables:
        return pd.DataFrame()
    features = pd.concat(tables, ignore_index=True)
    if features.empty:
        return features
    features["time"] = pd.to_datetime(features["time"])
    all_times = pd.date_range(features.time.min().floor("h"), features.time.max().floor("h"), freq="1h")
    frame_lookup = pd.Series(np.arange(len(all_times), dtype=np.int32), index=all_times)
    features["frame"] = features["time"].dt.floor("h").map(frame_lookup).astype("int32")
    return features.sort_values(["time", "feature"]).reset_index(drop=True)


def month_manifest(settings: Settings, month: str) -> dict:
    return {
        "kind": "hourly_tobac_month",
        "pipeline_version": PIPELINE_VERSION,
        "month": month,
        "settings": settings.fingerprint,
        "halo_hours": settings.halo_hours,
        "input_dates": [f"{day:%F}" for day in days_with_halo(settings, month)],
    }


def linked_manifest(settings: Settings, month: str) -> dict:
    manifest = month_manifest(settings, month).copy()
    manifest["kind"] = "hourly_tobac_linked_tracks"
    return manifest


def segment_stats_path(settings: Settings, month: str, day: pd.Timestamp) -> Path:
    return month_path(settings, month, f"segment_stats/stats_{day:%Y%m%d}.pkl.gz")


def raw_mask_path(settings: Settings, month: str, day: pd.Timestamp) -> Path:
    return month_path(settings, month, f"segmentation/segmentation_{day:%Y%m%d}.nc")


def segment_manifest(settings: Settings, month: str, day: pd.Timestamp) -> dict:
    return {"kind": "hourly_tobac_segmentation", "pipeline_version": PIPELINE_VERSION, "month": month, "date": f"{day:%F}", "settings": settings.fingerprint}


def empty_mask(hourly: xr.Dataset) -> xr.DataArray:
    return xr.zeros_like(hourly["rlut"], dtype=np.int32).rename("mask")


def segment_one_day(settings: Settings, month: str, day: pd.Timestamp, tracks: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """Segment one day for a monthly track window and checkpoint its statistics."""
    stats_output = segment_stats_path(settings, month, day)
    mask_output = raw_mask_path(settings, month, day)
    expected = segment_manifest(settings, month, day)
    if not force and valid_table(stats_output, expected) and valid_mask(mask_output, expected):
        return pd.read_pickle(stats_output, compression="gzip")

    import tobac

    hourly, _ = open_hourly(settings, day)
    tb = brightness_temperature(hourly["rlut"])
    day_tracks = tracks[pd.to_datetime(tracks["time"]).dt.normalize() == day].copy()
    # `linking_trackpy` uses frames across the complete month+halo window;
    # segmentation receives only this one daily field, so give it local
    # 0..23 frame numbers while retaining the linked track IDs and timestamps.
    if not day_tracks.empty:
        day_tracks["frame"] = pd.to_datetime(day_tracks["time"]).dt.hour.astype("int32")
    if day_tracks.empty:
        mask = empty_mask(hourly)
        result = day_tracks
    else:
        mask, result = tobac.segmentation.segmentation(
            day_tracks,
            tb,
            dxy=settings.dxy_m,
            threshold=settings.segmentation_threshold,
            target="minimum",
            PBC_flag="hdim_2",
            seed_3D_flag="box",
        )
        mask = mask.rename("mask").astype("int32")
        result = tobac.calculate_area(result, mask, method_area="latlon")
        result = tobac.utils.bulk_statistics.get_statistics_from_mask(
            result, mask, tb, statistic={"min_tb": np.nanmin}, default=np.nan
        )
        result = tobac.utils.bulk_statistics.get_statistics_from_mask(
            result, mask, hourly["pr_mm_h"],
            statistic={"max_precip_mm_h": np.nanmax, "mean_precip_mm_h": np.nanmean}, default=np.nan,
        )
        result["rain_volume_kg_h"] = result["mean_precip_mm_h"] * result["area"]
    atomic_netcdf(mask_output, xr.Dataset({"mask": mask}), expected)
    atomic_table(stats_output, result, expected)
    return result


def longest_hourly_run(times: pd.Series, condition: pd.Series) -> int:
    selected = pd.DatetimeIndex(pd.to_datetime(times[condition]).sort_values().unique())
    if not len(selected):
        return 0
    run = best = 1
    for previous, current in zip(selected[:-1], selected[1:]):
        if current - previous == pd.Timedelta(hours=1):
            run += 1
        else:
            best, run = max(best, run), 1
    return max(best, run)


def classify_mcs(settings: Settings, stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the notebook thresholds with an unambiguous hourly duration test."""
    if stats.empty:
        stats["mcs_flag"] = pd.Series(dtype=bool)
        return stats, pd.DataFrame()
    records = []
    for track, group in stats[stats["track"] != -1].groupby("track", sort=True):
        clusters = []
        for time, frame in group.groupby(pd.to_datetime(group["time"]).dt.floor("h"), sort=True):
            clusters.append({
                "time": time,
                "area_m2": frame["area"].sum(),
                "max_precip_mm_h": frame["max_precip_mm_h"].max(),
                "rain_volume_kg_h": frame["rain_volume_kg_h"].sum(),
                "min_tb": frame["min_tb"].min(),
            })
        cluster = pd.DataFrame(clusters).sort_values("time")
        rain_hours = longest_hourly_run(cluster["time"], cluster["max_precip_mm_h"] >= settings.rain_threshold_mm_h)
        area_hours = longest_hourly_run(cluster["time"], cluster["area_m2"] >= settings.area_threshold_m2)
        duration_hours = len(pd.DatetimeIndex(cluster["time"]).unique())
        is_mcs = bool(
            rain_hours >= settings.min_hours
            and area_hours >= settings.min_hours
            and cluster["rain_volume_kg_h"].max() >= settings.rain_volume_threshold_kg_h
            and cluster["min_tb"].min() <= settings.cold_core_threshold
            and duration_hours >= 2
        )
        records.append({
            "track": track,
            "mcs_flag": is_mcs,
            "start_time": cluster["time"].min(),
            "end_time": cluster["time"].max(),
            "duration_hours": duration_hours,
            "max_area_m2": cluster["area_m2"].max(),
            "max_precip_mm_h": cluster["max_precip_mm_h"].max(),
            "max_rain_volume_kg_h": cluster["rain_volume_kg_h"].max(),
            "min_tb": cluster["min_tb"].min(),
            "max_rain_hours": rain_hours,
            "max_area_hours": area_hours,
        })
    mcs_tracks = pd.DataFrame(records)
    flag = mcs_tracks.set_index("track")["mcs_flag"] if len(mcs_tracks) else pd.Series(dtype=bool)
    result = stats.copy()
    result["mcs_flag"] = result["track"].map(flag).fillna(False).astype(bool)
    return result, mcs_tracks


def relabel_mask(mask: xr.DataArray, mapping: pd.Series) -> xr.DataArray:
    """Map feature labels to track labels without assuming consecutive IDs."""
    labels = np.asarray(mask.values, dtype=np.int64)
    keys = mapping.index.to_numpy(dtype=np.int64)
    values = mapping.to_numpy(dtype=np.int64)
    order = np.argsort(keys)
    keys, values = keys[order], values[order]
    flat = labels.ravel()
    positions = np.searchsorted(keys, flat)
    matched = (positions < len(keys)) & (keys[np.minimum(positions, max(len(keys) - 1, 0))] == flat) if len(keys) else np.zeros(flat.size, bool)
    out = np.zeros(flat.size, dtype=np.int32)
    if len(keys):
        out[matched] = values[positions[matched]].astype(np.int32)
    return xr.DataArray(out.reshape(labels.shape), coords=mask.coords, dims=mask.dims, name="mask")


def local_mask_path(settings: Settings, month: str, day: pd.Timestamp) -> Path:
    return Path(settings.output_root) / "masks_local" / f"{day:%Y}" / f"{day:%m}" / f"mcs_local_{day:%Y%m%d}.nc"


def global_mask_path(settings: Settings, day: pd.Timestamp) -> Path:
    return Path(settings.output_root) / "masks" / f"{day:%Y}" / f"{day:%m}" / f"mcs_{day:%Y%m%d}.nc"


def run_month(settings: Settings, month: str, detect_missing: bool, force: bool = False) -> Path:
    """Link a month and produce local-ID masks for its core dates."""
    month = re.sub(r"[^0-9]", "", month)
    if not re.fullmatch(r"\d{6}", month):
        raise ValueError("month must be YYYYMM")
    output = month_path(settings, month, "tracks_local.pkl.gz")
    expected = month_manifest(settings, month)
    if not force and valid_table(output, expected):
        LOG.info("monthly tracks exist: %s", output)
        return output

    link_output = month_path(settings, month, "linked_tracks.pkl.gz")
    link_expected = linked_manifest(settings, month)
    if not force and valid_table(link_output, link_expected):
        LOG.info("linked tracks exist: %s", link_output)
        tracks = pd.read_pickle(link_output, compression="gzip")
    else:
        import tobac

        window_days = days_with_halo(settings, month)
        features = load_features(settings, window_days, detect_missing=detect_missing)
        if features.empty:
            tracks = features.assign(track=pd.Series(dtype="int64"))
        else:
            tracks = tobac.linking_trackpy(
                features, None, dt=3600.0, dxy=settings.dxy_m, v_max=settings.max_speed_m_s,
                method_linking="predict", stubs=2, subnetwork_size=settings.link_subnetwork_size,
                PBC_flag="hdim_2", min_h2=0, max_h2=3600,
            )
            merges = tobac.merge_split.merge_split_MEST(
                tracks, dxy=settings.dxy_m, distance=settings.min_distance_m, frame_len=1,
                PBC_flag="hdim_2", min_h2=0, max_h2=3600,
            )
            tracks["track"] = merges.feature_parent_track_id.to_numpy()
            tracks["time_track"] = pd.to_datetime(tracks["time"]) - tracks.groupby("track")["time"].transform("min")
        atomic_table(link_output, tracks, link_expected)
        LOG.info("wrote linked tracks checkpoint: %s", link_output)

    window_days = days_with_halo(settings, month)
    daily_stats = [segment_one_day(settings, month, day, tracks, force=force) for day in window_days]
    stats = pd.concat(daily_stats, ignore_index=True) if daily_stats else pd.DataFrame()
    tracks_with_mcs, mcs_tracks = classify_mcs(settings, stats)
    atomic_table(output, tracks_with_mcs, expected)
    atomic_table(month_path(settings, month, "mcs_tracks_local.pkl.gz"), mcs_tracks, expected)

    core_days = month_days(month)
    mcs_features = tracks_with_mcs[tracks_with_mcs.get("mcs_flag", False)] if not tracks_with_mcs.empty else tracks_with_mcs
    mapping = mcs_features.drop_duplicates("feature").set_index("feature")["track"] if not mcs_features.empty else pd.Series(dtype="int64")
    for day in core_days:
        raw = raw_mask_path(settings, month, day)
        local = local_mask_path(settings, month, day)
        mask_expected = {"kind": "hourly_tobac_local_mcs_mask", "pipeline_version": PIPELINE_VERSION, "month": month, "date": f"{day:%F}", "settings": settings.fingerprint}
        if force or not valid_mask(local, mask_expected):
            with xr.open_dataset(raw) as ds:
                local_mask = relabel_mask(ds["mask"], mapping)
            atomic_netcdf(local, xr.Dataset({"mask": local_mask}), mask_expected)
    LOG.info("completed month %s: %d MCS tracks", month, int(mcs_tracks.get("mcs_flag", pd.Series(dtype=bool)).sum()))
    return output


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


def available_months(settings: Settings) -> list[str]:
    return [f"{day:%Y%m}" for day in pd.date_range(parse_timestamp(settings.start), parse_timestamp(settings.end), freq="MS")]


def stitch(settings: Settings, force: bool = False) -> Path:
    """Unify local track IDs when the same feature is present in adjacent halos."""
    months = available_months(settings)
    output = Path(settings.output_root) / "stitch" / "global_track_map.pkl.gz"
    expected = {"kind": "hourly_tobac_global_stitch", "pipeline_version": PIPELINE_VERSION, "settings": settings.fingerprint, "months": months}
    if not force and valid_table(output, expected):
        return output
    local_tables: dict[str, pd.DataFrame] = {}
    union = UnionFind()
    for month in months:
        path = month_path(settings, month, "tracks_local.pkl.gz")
        if not valid_table(path, month_manifest(settings, month)):
            raise FileNotFoundError(f"Month {month} is not completed: {path}")
        frame = pd.read_pickle(path, compression="gzip")
        frame = frame[(frame["track"] != -1) & frame["mcs_flag"]].copy()
        frame["local_key"] = month + ":" + frame["track"].astype(str)
        local_tables[month] = frame
        for key in frame["local_key"].unique():
            union.find(key)
    for left_month, right_month in zip(months[:-1], months[1:]):
        left = local_tables[left_month][["feature", "local_key"]]
        right = local_tables[right_month][["feature", "local_key"]]
        for pair in left.merge(right, on="feature", suffixes=("_left", "_right"))[["local_key_left", "local_key_right"]].itertuples(index=False):
            union.union(pair.local_key_left, pair.local_key_right)
    rows = []
    for month, frame in local_tables.items():
        rows.append(frame[["local_key", "track", "start_time", "end_time"]].drop_duplicates("local_key").assign(month=month))
    mapping = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["local_key", "track", "start_time", "end_time", "month"])
    if not mapping.empty:
        mapping["component"] = mapping["local_key"].map(union.find)
        order = mapping.groupby("component")["start_time"].min().sort_values().index
        global_ids = {component: index + 1 for index, component in enumerate(order)}
        mapping["global_track_id"] = mapping["component"].map(global_ids).astype("int32")
    atomic_table(output, mapping, expected)

    # A compact global feature/track table is the primary analysis product for
    # linking MCS occurrences to precipitation extremes and tropical waves.
    global_features: list[pd.DataFrame] = []
    for month, frame in local_tables.items():
        core_start, core_end = month_days(month)[[0, -1]]
        core = frame[(pd.to_datetime(frame["time"]) >= core_start) & (pd.to_datetime(frame["time"]) < core_end + pd.Timedelta(days=1))].copy()
        if core.empty:
            continue
        ids = mapping[mapping["month"] == month][["track", "global_track_id"]]
        core = core.merge(ids, on="track", how="inner")
        global_features.append(core)
    combined = pd.concat(global_features, ignore_index=True) if global_features else pd.DataFrame()
    if not combined.empty:
        combined = combined.drop_duplicates("feature").sort_values(["global_track_id", "time", "feature"])
        summary = combined.groupby("global_track_id", as_index=False).agg(
            start_time=("time", "min"), end_time=("time", "max"),
            n_features=("feature", "size"), min_tb=("min_tb", "min"),
            max_precip_mm_h=("max_precip_mm_h", "max"),
            max_feature_area_m2=("area", "max"),
            max_rain_volume_kg_h=("rain_volume_kg_h", "max"),
        )
        summary["duration_hours"] = (pd.to_datetime(summary["end_time"]) - pd.to_datetime(summary["start_time"])) / pd.Timedelta(hours=1) + 1
    else:
        summary = pd.DataFrame(columns=["global_track_id", "start_time", "end_time", "n_features", "duration_hours"])
    atomic_table(Path(settings.output_root) / "stitch" / "mcs_features_global.pkl.gz", combined, expected)
    atomic_table(Path(settings.output_root) / "stitch" / "mcs_tracks_global.pkl.gz", summary, expected)
    # Export final masks only after global IDs are stable.  This is a separate
    # pass so interrupted monthly jobs never have to rewrite prior months.
    by_month = {
        month: frame.set_index("track")["global_track_id"]
        for month, frame in mapping.groupby("month")
    } if not mapping.empty else {}
    for month in months:
        local_to_global = by_month.get(month, pd.Series(dtype="int64"))
        for day in month_days(month):
            local_path = local_mask_path(settings, month, day)
            global_path = global_mask_path(settings, day)
            mask_expected = {
                "kind": "hourly_tobac_global_mcs_mask", "pipeline_version": PIPELINE_VERSION, "month": month,
                "date": f"{day:%F}", "settings": settings.fingerprint,
            }
            if not force and valid_mask(global_path, mask_expected):
                continue
            if not local_path.exists():
                raise FileNotFoundError(f"Missing completed local MCS mask: {local_path}")
            with xr.open_dataset(local_path) as ds:
                global_mask = relabel_mask(ds["mask"], local_to_global)
            atomic_netcdf(global_path, xr.Dataset({"mask": global_mask}), mask_expected)
    LOG.info("stitched %d local MCS tracks into %d global tracks", len(mapping), mapping.get("global_track_id", pd.Series()).nunique())
    return output


def build_settings(args: argparse.Namespace) -> Settings:
    return Settings(source_root=str(args.source_root), output_root=str(args.output_root), start=str(args.start), end=str(args.end))


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source-root", type=Path, default=DEFAULT_INPUT)
    common.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    common.add_argument("--start", default=START.strftime("%F"))
    common.add_argument("--end", default=END.strftime("%F"))
    common.add_argument("--force", action="store_true", help="Regenerate even if a valid checkpoint exists")
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    detect = sub.add_parser("detect-day", parents=[common])
    detect.add_argument("--date", required=True)
    month = sub.add_parser("run-month", parents=[common])
    month.add_argument("--month", required=True, help="YYYYMM")
    month.add_argument("--detect-missing", action="store_true", help="Create missing daily feature checkpoints")
    sub.add_parser("stitch", parents=[common])
    return root


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOGLEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    args = parser().parse_args()
    settings = build_settings(args)
    if args.command == "detect-day":
        detect_day(settings, parse_timestamp(args.date), force=args.force)
    elif args.command == "run-month":
        run_month(settings, args.month, detect_missing=args.detect_missing, force=args.force)
    elif args.command == "stitch":
        stitch(settings, force=args.force)


if __name__ == "__main__":
    main()
