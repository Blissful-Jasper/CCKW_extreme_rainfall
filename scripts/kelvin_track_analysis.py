"""Robust tracking and life-cycle analysis of convective Kelvin-wave crests.

The routines use positive convective amplitude (``-OLR`` for filtered OLR),
circular longitude, hysteresis thresholds, global one-to-one assignment, and
track-level quality control.  They are intentionally notebook-friendly and do
not perform file I/O unless an MCS reader is explicitly called.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from scipy.stats import mannwhitneyu


EARTH_CIRCUMFERENCE_M = 2.0 * np.pi * 6_371_000.0


@dataclass(frozen=True)
class KelvinTrackConfig:
    birth_threshold_std: float = 1.0
    continuation_threshold_std: float = 0.5
    prominence_std: float = 0.20
    min_peak_distance_deg: float = 8.0
    speed_min_ms: float = 8.0
    speed_max_ms: float = 30.0
    initial_speed_ms: float = 18.0
    max_gap_steps: int = 2
    min_points: int = 5
    min_duration_days: float = 4.0
    min_lon_span_deg: float = 25.0
    min_mean_amp_std: float = 0.55
    min_speed_r2: float = 0.50
    position_cost_scale_deg: float = 8.0
    speed_change_cost_scale_ms: float = 6.0
    amplitude_cost_weight: float = 0.20


def _median_timestep_hours(time: xr.DataArray) -> float:
    dt_ns = np.diff(time.values.astype("datetime64[ns]").astype("int64"))
    if len(dt_ns) == 0 or np.any(dt_ns <= 0):
        raise ValueError("time must contain at least two strictly increasing values")
    dt_hours = float(np.median(dt_ns) / 3.6e12)
    if not np.allclose(dt_ns / 3.6e12, dt_hours, rtol=0.0, atol=1.0e-5):
        raise ValueError("time must be regularly sampled before Kelvin tracking")
    return dt_hours


def ms_to_deg_per_step(speed_ms: float, dt_hours: float, lat: float = 0.0) -> float:
    circumference = EARTH_CIRCUMFERENCE_M * np.cos(np.deg2rad(lat))
    return speed_ms * dt_hours * 3600.0 / circumference * 360.0


def circular_eastward_delta(lon_new: float, lon_old: float) -> float:
    """Eastward angular displacement in [0, 360)."""
    return float((lon_new - lon_old) % 360.0)


def standardize_convective_kelvin(
    kelvin_eq: xr.DataArray,
    var_type: str = "olr",
    scale: xr.DataArray | float | None = None,
) -> xr.DataArray:
    """Return positive convective amplitude in standard-deviation units."""
    da = kelvin_eq.transpose("time", "lon")
    sign = -1.0 if var_type.lower() == "olr" else 1.0
    convective = sign * da
    if scale is None:
        scale = convective.std(("time", "lon"), skipna=True)
    standardized = convective / scale
    standardized.name = "convective_kelvin_std"
    standardized.attrs.update(
        standardization="positive values are convectively active; divided by supplied/global standard deviation",
        source_variable_type=var_type,
    )
    return standardized


def _cyclic_segments(mask: np.ndarray) -> list[np.ndarray]:
    """Return connected True runs on a cyclic one-dimensional grid."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cuts = np.where(np.diff(idx) > 1)[0] + 1
    segments = [part for part in np.split(idx, cuts) if part.size]
    if len(segments) > 1 and mask[0] and mask[-1]:
        merged = np.r_[segments[-1], segments[0]]
        segments = [merged, *segments[1:-1]]
    return segments


def identify_and_track_wave_packets(
    kelvin_std: xr.DataArray,
    config: KelvinTrackConfig = KelvinTrackConfig(),
    lat: float = 0.0,
    min_packet_duration_days: float = 3.0,
    min_core_duration_days: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, xr.DataArray]:
    """Identify strong 2-D wave packets first, then extract an internal ridge.

    A packet must contain a >= ``birth_threshold_std`` core. Its complete
    support is allowed to extend through >= ``continuation_threshold_std``
    values. Cyclic longitude segments are joined forward in time only when at
    least one pair of pixels satisfies the configured eastward Kelvin speed.
    Short, weak, slow/westward and erratic objects are removed at object level.

    Returns
    -------
    points
        One internal ridge point per packet and available time step.
    summary
        Object and ridge quality metrics for retained packets.
    packet_labels
        Integer labels for retained persistent >=1-sigma core regions
        (0 is rejected/background).
    """
    da = kelvin_std.transpose("time", "lon")
    values = np.asarray(da.values, dtype=float)
    lons = np.mod(np.asarray(da.lon.values, dtype=float), 360.0)
    times = pd.to_datetime(da.time.values)
    dt_hours = _median_timestep_hours(da.time)
    lo = ms_to_deg_per_step(config.speed_min_ms, dt_hours, lat)
    hi = ms_to_deg_per_step(config.speed_max_ms, dt_hours, lat)
    initial = ms_to_deg_per_step(config.initial_speed_ms, dt_hours, lat)
    support = np.isfinite(values) & (values >= config.continuation_threshold_std)
    core = np.isfinite(values) & (values >= config.birth_threshold_std)

    nodes: list[dict] = []
    by_time: dict[int, list[int]] = {}
    for time_idx in range(values.shape[0]):
        for lon_indices in _cyclic_segments(support[time_idx]):
            node_id = len(nodes)
            nodes.append({"time_idx": time_idx, "lon_indices": lon_indices})
            by_time.setdefault(time_idx, []).append(node_id)
    # Associate already-detected regions one-to-one. A plain union of every
    # compatible pair percolates through split/merge branches and can create
    # unphysical multi-year objects. Hungarian assignment prevents that while
    # retaining the object-first (rather than peak-first) definition.
    node_center: dict[int, float] = {}
    for node_id, node in enumerate(nodes):
        idx = node["lon_indices"]
        amp = values[node["time_idx"], idx]
        angle = np.deg2rad(lons[idx])
        node_center[node_id] = float(
            np.mod(np.rad2deg(np.arctan2(np.sum(amp * np.sin(angle)), np.sum(amp * np.cos(angle)))), 360.0)
        )
    active_objects: dict[int, dict] = {}
    components: dict[int, list[int]] = {}
    next_object_id = 1
    for time_idx in range(values.shape[0]):
        current_ids = by_time.get(time_idx, [])
        eligible_ids = [
            object_id for object_id, state in active_objects.items()
            if time_idx - state["last_time"] <= config.max_gap_steps + 1
        ]
        expired = set(active_objects) - set(eligible_ids)
        for object_id in expired:
            active_objects.pop(object_id)
        cost = np.full((len(eligible_ids), len(current_ids)), np.inf)
        proposed_unwrapped: dict[tuple[int, int], float] = {}
        for row_i, object_id in enumerate(eligible_ids):
            state = active_objects[object_id]
            gap = time_idx - state["last_time"]
            predicted = state["last_unwrapped"] + state["velocity"] * gap
            old_idx = nodes[state["last_node"]]["lon_indices"]
            for col_i, node_id in enumerate(current_ids):
                new_idx = nodes[node_id]["lon_indices"]
                pixel_delta = (lons[new_idx, None] - lons[old_idx][None, :]) % 360.0
                if not np.any((pixel_delta >= lo * gap) & (pixel_delta <= hi * gap)):
                    continue
                center_delta = circular_eastward_delta(node_center[node_id], state["last_lon"])
                center_unwrapped = state["last_unwrapped"] + center_delta
                center_speed = center_delta / gap
                if center_speed < lo or center_speed > hi:
                    # Broad contours can have slow-moving geometric edges; use
                    # the physically admissible pixel displacement nearest the
                    # predicted object speed to unwrap the new center.
                    admissible = pixel_delta[(pixel_delta >= lo * gap) & (pixel_delta <= hi * gap)]
                    center_delta = float(admissible[np.argmin(np.abs(admissible - state["velocity"] * gap))])
                    center_unwrapped = state["last_unwrapped"] + center_delta
                    center_speed = center_delta / gap
                cost[row_i, col_i] = (
                    abs(center_unwrapped - predicted) / config.position_cost_scale_deg
                    + abs(center_speed - state["velocity"]) / max(
                        ms_to_deg_per_step(config.speed_change_cost_scale_ms, dt_hours, lat), 1e-6
                    )
                    + 0.25 * (gap - 1)
                    - 0.10 * float(np.nanmax(values[time_idx, new_idx]))
                )
                proposed_unwrapped[(row_i, col_i)] = center_unwrapped
        assigned_nodes: set[int] = set()
        if cost.size and np.isfinite(cost).any():
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1.0e9))
            for row_i, col_i in zip(rows, cols):
                if not np.isfinite(cost[row_i, col_i]):
                    continue
                object_id, node_id = eligible_ids[row_i], current_ids[col_i]
                state = active_objects[object_id]
                gap = time_idx - state["last_time"]
                unwrapped = proposed_unwrapped[(row_i, col_i)]
                new_velocity = (unwrapped - state["last_unwrapped"]) / gap
                state.update(
                    last_time=time_idx,
                    last_node=node_id,
                    last_lon=node_center[node_id],
                    last_unwrapped=unwrapped,
                    velocity=float(0.6 * state["velocity"] + 0.4 * new_velocity),
                )
                components[object_id].append(node_id)
                assigned_nodes.add(node_id)
        for node_id in current_ids:
            if node_id in assigned_nodes:
                continue
            object_id = next_object_id
            next_object_id += 1
            active_objects[object_id] = {
                "last_time": time_idx,
                "last_node": node_id,
                "last_lon": node_center[node_id],
                "last_unwrapped": node_center[node_id],
                "velocity": initial,
            }
            components[object_id] = [node_id]

    label_values = np.zeros_like(values, dtype=np.int32)
    point_rows: list[dict] = []
    object_rows: list[dict] = []
    retained_id = 0
    for component_nodes in components.values():
        component_times = sorted({nodes[node]["time_idx"] for node in component_nodes})
        if not component_times:
            continue
        duration_days = (times[component_times[-1]] - times[component_times[0]]).total_seconds() / 86400.0
        has_core = any(
            core[nodes[node]["time_idx"], nodes[node]["lon_indices"]].any()
            for node in component_nodes
        )
        if not has_core or duration_days < min_packet_duration_days or len(component_times) < 3:
            continue

        retained_id += 1
        indices_by_time: dict[int, np.ndarray] = {}
        for node in component_nodes:
            t = nodes[node]["time_idx"]
            indices_by_time.setdefault(t, np.array([], dtype=int))
            indices_by_time[t] = np.unique(np.r_[indices_by_time[t], nodes[node]["lon_indices"]])
            label_values[t, nodes[node]["lon_indices"]] = retained_id

        ridge: list[dict] = []
        for t in component_times:
            lon_idx = indices_by_time[t]
            amp = values[t, lon_idx]
            core_here = core[t, lon_idx]
            angles = np.deg2rad(lons[lon_idx])
            packet_center = np.mod(
                np.rad2deg(np.arctan2(np.sum(amp * np.sin(angles)), np.sum(amp * np.cos(angles)))),
                360.0,
            )
            if not ridge:
                selectable_amp = np.where(core_here, amp, np.nan) if core_here.any() else amp
                choice = int(np.nanargmax(selectable_amp))
                unwrapped = float(lons[lon_idx[choice]])
                speed = np.nan
            else:
                last = ridge[-1]
                gap = t - last["time_idx"]
                velocity = _track_velocity_deg_step(ridge, initial)
                east = (lons[lon_idx] - last["lon"]) % 360.0
                valid = (east >= lo * gap) & (east <= hi * gap)
                if not valid.any():
                    continue
                candidate_unwrapped = last["lon_unwrapped"] + east
                predicted = last["lon_unwrapped"] + velocity * gap
                score = amp - 0.25 * np.abs(candidate_unwrapped - predicted) / config.position_cost_scale_deg
                score[~valid] = -np.inf
                if core_here.any() and np.any(valid & core_here):
                    score[~core_here] = -np.inf
                choice = int(np.argmax(score))
                unwrapped = float(candidate_unwrapped[choice])
                speed = float(east[choice] / gap)
            ridge.append(
                {
                    "track_id": retained_id,
                    "packet_id": retained_id,
                    "time_idx": int(t),
                    "time": times[t],
                    "lon_idx": int(lon_idx[choice]),
                    "lon": float(lons[lon_idx[choice]]),
                    "lon_unwrapped": unwrapped,
                    "packet_center_lon": float(packet_center),
                    "amp_std": float(amp[choice]),
                    "prominence_std": float(max(0.0, amp[choice] - config.continuation_threshold_std)),
                    "strong_birth": bool(amp[choice] >= config.birth_threshold_std),
                    "speed_deg_step": speed,
                    "packet_n_lon_pixels": int(len(lon_idx)),
                    "packet_mean_amp_std": float(np.nanmean(amp)),
                    "packet_max_amp_std": float(np.nanmax(amp)),
                }
            )
        if len(ridge) < 2:
            continue
        point_rows.extend(ridge)
        object_rows.append(
            {
                "packet_id": retained_id,
                "support_start_time": times[component_times[0]],
                "support_end_time": times[component_times[-1]],
                "support_duration_days": duration_days,
                "support_n_times": len(component_times),
                "support_pixel_count": int(sum(len(v) for v in indices_by_time.values())),
                "core_pixel_count": int(sum(core[t, idx].sum() for t, idx in indices_by_time.items())),
            }
        )

    points = pd.DataFrame(point_rows)
    if points.empty:
        labels = xr.DataArray(label_values, coords=da.coords, dims=da.dims, name="kelvin_packet_id")
        return points, pd.DataFrame(), labels
    # Final recorded ridges must be inside the >=1-sigma core contour. The
    # 0.5-sigma support was used only to establish packet continuity.
    points = points[points.amp_std >= config.birth_threshold_std].copy()
    core_segments = []
    next_track_id = 1
    min_core_steps = max(1, int(np.ceil(min_core_duration_days * 24.0 / dt_hours)))
    for packet_id, group in points.groupby("packet_id"):
        group = group.sort_values("time_idx")
        segment_key = group.time_idx.diff().fillna(1).gt(1).cumsum()
        for _, segment in group.groupby(segment_key):
            if len(segment) < min_core_steps:
                continue
            segment = segment.copy()
            segment["track_id"] = next_track_id
            core_segments.append(segment)
            next_track_id += 1
    points = pd.concat(core_segments, ignore_index=True) if core_segments else pd.DataFrame()
    if points.empty:
        labels = xr.DataArray(np.zeros_like(label_values), coords=da.coords, dims=da.dims, name="kelvin_core_track_id")
        return points, pd.DataFrame(), labels
    points = points.sort_values(["track_id", "time_idx"]).reset_index(drop=True)
    points["speed_ms"] = points.speed_deg_step / ms_to_deg_per_step(1.0, dt_hours, lat)

    # Reuse the same ridge-level quality diagnostics as the peak-first tracker.
    summary_rows = []
    for track_id, group in points.groupby("track_id"):
        x = (group.time - group.time.min()).dt.total_seconds().to_numpy() / 86400.0
        y = group.lon_unwrapped.to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / ss_tot if ss_tot > 0 else 0.0
        summary_rows.append(
            {
                "track_id": int(track_id),
                "start_time": group.time.min(),
                "end_time": group.time.max(),
                "n_points": len(group),
                "duration_days": (group.time.max() - group.time.min()).total_seconds() / 86400.0,
                "lon_span_deg": float(y.max() - y.min()),
                "mean_amp_std": group.amp_std.mean(),
                "peak_amp_std": group.amp_std.max(),
                "mean_prominence_std": group.prominence_std.mean(),
                "fit_speed_ms": slope / ms_to_deg_per_step(1.0, 24.0, lat),
                "speed_r2": r2,
                "gap_fraction": 1.0 - len(group) / (group.time_idx.max() - group.time_idx.min() + 1),
            }
        )
    packet_lookup = points.groupby("track_id", as_index=False).packet_id.first()
    summary = (
        pd.DataFrame(summary_rows)
        .merge(packet_lookup, on="track_id", how="left")
        .merge(pd.DataFrame(object_rows).rename(columns={"track_id": "packet_id"}), on="packet_id", how="left")
    )
    keep = summary[
        (summary.n_points >= config.min_points)
        & (summary.duration_days >= max(config.min_duration_days, min_packet_duration_days))
        & (summary.lon_span_deg >= config.min_lon_span_deg)
        & (summary.mean_amp_std >= config.min_mean_amp_std)
        & (summary.peak_amp_std >= config.birth_threshold_std)
        & summary.fit_speed_ms.between(config.speed_min_ms, config.speed_max_ms)
        & (summary.speed_r2 >= config.min_speed_r2)
    ].copy()
    keep["quality_pass"] = True
    points = points[points.track_id.isin(keep.track_id)].copy()
    # Rebuild labels so they contain only >=1-sigma pixels belonging to final
    # persistent core tracks, never isolated support pixels.
    core_label_values = np.zeros_like(label_values, dtype=np.int32)
    for track_id, group in points.groupby("track_id"):
        packet_id = int(group.packet_id.iloc[0])
        for time_idx in group.time_idx.astype(int):
            select = (label_values[time_idx] == packet_id) & core[time_idx]
            core_label_values[time_idx, select] = int(track_id)
    labels = xr.DataArray(
        core_label_values,
        coords=da.coords,
        dims=da.dims,
        name="kelvin_core_track_id",
        attrs={
            "core_threshold_std": config.birth_threshold_std,
            "support_threshold_std": config.continuation_threshold_std,
            "min_packet_duration_days": min_packet_duration_days,
            "min_core_duration_days": min_core_duration_days,
            "note": "Only persistent >=1-sigma core pixels are labelled; 0.5-sigma support is connectivity-only.",
        },
    )
    return points.reset_index(drop=True), keep.reset_index(drop=True), labels


def _track_velocity_deg_step(points: list[dict], fallback: float) -> float:
    if len(points) < 2:
        return fallback
    recent = points[-4:]
    velocities = []
    for left, right in zip(recent[:-1], recent[1:]):
        dt = right["time_idx"] - left["time_idx"]
        if dt > 0:
            velocities.append((right["lon_unwrapped"] - left["lon_unwrapped"]) / dt)
    return float(np.median(velocities)) if velocities else fallback


def track_crests(
    candidates: pd.DataFrame,
    time: xr.DataArray,
    config: KelvinTrackConfig = KelvinTrackConfig(),
    lat: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Track crests with circular longitude and Hungarian one-to-one matching."""
    if candidates.empty:
        return pd.DataFrame(), pd.DataFrame()
    dt_hours = _median_timestep_hours(time)
    lo = ms_to_deg_per_step(config.speed_min_ms, dt_hours, lat)
    hi = ms_to_deg_per_step(config.speed_max_ms, dt_hours, lat)
    initial = ms_to_deg_per_step(config.initial_speed_ms, dt_hours, lat)
    active: dict[int, list[dict]] = {}
    finished: list[list[dict]] = []
    next_id = 1

    all_steps = range(int(candidates.time_idx.min()), int(candidates.time_idx.max()) + 1)
    grouped = {int(k): v.reset_index(drop=True) for k, v in candidates.groupby("time_idx")}
    for step in all_steps:
        current = grouped.get(step, pd.DataFrame(columns=candidates.columns))
        eligible = {
            track_id: points
            for track_id, points in active.items()
            if step - points[-1]["time_idx"] <= config.max_gap_steps + 1
        }
        expired = set(active) - set(eligible)
        for track_id in expired:
            finished.append(active.pop(track_id))

        track_ids = list(eligible)
        cost = np.full((len(track_ids), len(current)), np.inf)
        match_meta: dict[tuple[int, int], tuple[float, float]] = {}
        for row_i, track_id in enumerate(track_ids):
            points = eligible[track_id]
            last = points[-1]
            gap = step - last["time_idx"]
            velocity = _track_velocity_deg_step(points, initial)
            predicted = last["lon_unwrapped"] + velocity * gap
            for col_i, cand in current.iterrows():
                east_delta = circular_eastward_delta(cand.lon, last["lon"])
                speed = east_delta / gap
                if speed < lo or speed > hi:
                    continue
                lon_unwrapped = last["lon_unwrapped"] + east_delta
                position_error = abs(lon_unwrapped - predicted)
                speed_change = abs(speed - velocity)
                amp_reward = config.amplitude_cost_weight * float(cand.amp_std)
                cost[row_i, col_i] = (
                    position_error / config.position_cost_scale_deg
                    + speed_change / max(ms_to_deg_per_step(config.speed_change_cost_scale_ms, dt_hours, lat), 1e-6)
                    + 0.25 * (gap - 1)
                    - amp_reward
                )
                match_meta[(row_i, col_i)] = (lon_unwrapped, speed)

        assigned_candidates: set[int] = set()
        if cost.size and np.isfinite(cost).any():
            finite_cost = np.where(np.isfinite(cost), cost, 1.0e9)
            rows, cols = linear_sum_assignment(finite_cost)
            for row_i, col_i in zip(rows, cols):
                if not np.isfinite(cost[row_i, col_i]):
                    continue
                track_id = track_ids[row_i]
                cand = current.iloc[col_i].to_dict()
                lon_unwrapped, speed = match_meta[(row_i, col_i)]
                cand.update(track_id=track_id, lon_unwrapped=lon_unwrapped, speed_deg_step=speed)
                active[track_id].append(cand)
                assigned_candidates.add(int(col_i))

        for col_i, cand in current.iterrows():
            if int(col_i) in assigned_candidates or not bool(cand.strong_birth):
                continue
            point = cand.to_dict()
            point.update(track_id=next_id, lon_unwrapped=float(cand.lon), speed_deg_step=np.nan)
            active[next_id] = [point]
            next_id += 1

    finished.extend(active.values())
    points = pd.DataFrame([point for track in finished for point in track])
    if points.empty:
        return points, pd.DataFrame()
    points = points.sort_values(["track_id", "time_idx"]).reset_index(drop=True)
    points["speed_ms"] = points["speed_deg_step"] / ms_to_deg_per_step(1.0, dt_hours, lat)
    summary_rows = []
    for track_id, group in points.groupby("track_id"):
        group = group.sort_values("time_idx")
        duration_days = (group.time.max() - group.time.min()).total_seconds() / 86400.0
        lon_span = float(group.lon_unwrapped.max() - group.lon_unwrapped.min())
        x = (group.time - group.time.min()).dt.total_seconds().to_numpy() / 86400.0
        y = group.lon_unwrapped.to_numpy()
        slope, intercept = np.polyfit(x, y, 1) if len(group) >= 2 else (np.nan, np.nan)
        fitted = intercept + slope * x
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / ss_tot if ss_tot > 0 else 0.0
        fit_speed_ms = slope / ms_to_deg_per_step(1.0, 24.0, lat)
        summary_rows.append(
            {
                "track_id": int(track_id),
                "start_time": group.time.min(),
                "end_time": group.time.max(),
                "n_points": len(group),
                "duration_days": duration_days,
                "lon_span_deg": lon_span,
                "mean_amp_std": group.amp_std.mean(),
                "peak_amp_std": group.amp_std.max(),
                "mean_prominence_std": group.prominence_std.mean(),
                "fit_speed_ms": fit_speed_ms,
                "speed_r2": r2,
                "gap_fraction": 1.0 - len(group) / (group.time_idx.max() - group.time_idx.min() + 1),
            }
        )
    summary = pd.DataFrame(summary_rows)
    keep = summary[
        (summary.n_points >= config.min_points)
        & (summary.duration_days >= config.min_duration_days)
        & (summary.lon_span_deg >= config.min_lon_span_deg)
        & (summary.mean_amp_std >= config.min_mean_amp_std)
        & (summary.peak_amp_std >= config.birth_threshold_std)
        & summary.fit_speed_ms.between(config.speed_min_ms, config.speed_max_ms)
        & (summary.speed_r2 >= config.min_speed_r2)
    ].copy()
    keep["quality_pass"] = True
    points = points[points.track_id.isin(keep.track_id)].copy()
    return points.reset_index(drop=True), keep.reset_index(drop=True)


def classify_lifecycle_phases(
    points: pd.DataFrame,
    min_relative_amplitude: float = 0.55,
    smooth_window: int = 5,
    min_tendency_std_per_day: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify persistent positive/negative amplitude tendency along each ridge.

    A short Savitzky-Golay smoother suppresses one-step oscillations. Points
    below a fixed fraction of each track's smoothed maximum are ``weak``;
    near-zero tendencies are ``peak_or_neutral``. Tendency rather than position
    relative to one global maximum permits a retained ridge to weaken and later
    re-intensify without assigning the whole latter interval to ``decaying``.
    """
    out = points.copy()
    out["amp_smooth_std"] = np.nan
    out["relative_amp"] = np.nan
    out["amp_tendency_std_day"] = np.nan
    out["lifecycle_phase"] = "weak"
    phase_rows = []
    for track_id, idx in out.groupby("track_id").groups.items():
        group = out.loc[idx].sort_values("time_idx")
        amp = group.amp_std.to_numpy(dtype=float)
        window = min(smooth_window, len(amp) if len(amp) % 2 else len(amp) - 1)
        smooth = savgol_filter(amp, window, 2, mode="interp") if window >= 3 else amp.copy()
        peak_pos = int(np.argmax(smooth))
        rel = smooth / max(float(smooth[peak_pos]), 1.0e-12)
        time_days = (group.time - group.time.iloc[0]).dt.total_seconds().to_numpy() / 86400.0
        tendency = np.gradient(smooth, time_days) if len(group) >= 2 else np.zeros_like(smooth)
        phase = np.full(len(group), "weak", dtype=object)
        valid = rel >= min_relative_amplitude
        phase[valid & (tendency > min_tendency_std_per_day)] = "growing"
        phase[valid & (tendency < -min_tendency_std_per_day)] = "decaying"
        phase[valid & (np.abs(tendency) <= min_tendency_std_per_day)] = "peak_or_neutral"
        if len(smooth) >= 3:
            local_max = np.zeros(len(smooth), dtype=bool)
            local_max[1:-1] = (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] >= smooth[2:])
            phase[valid & local_max] = "peak_or_neutral"
        phase[peak_pos] = "peak_or_neutral"
        out.loc[group.index, "amp_smooth_std"] = smooth
        out.loc[group.index, "relative_amp"] = rel
        out.loc[group.index, "amp_tendency_std_day"] = tendency
        out.loc[group.index, "lifecycle_phase"] = phase
        phase_rows.append(
            {
                "track_id": int(track_id),
                "peak_time": group.time.iloc[peak_pos],
                "peak_lon": group.lon.iloc[peak_pos],
                "peak_amp_smooth_std": smooth[peak_pos],
                "n_growing": int(np.sum(phase == "growing")),
                "n_decaying": int(np.sum(phase == "decaying")),
                "balanced_phase_pass": bool(np.sum(phase == "growing") >= 2 and np.sum(phase == "decaying") >= 2),
            }
        )
    return out.sort_values(["track_id", "time_idx"]).reset_index(drop=True), pd.DataFrame(phase_rows)


def read_mcs_centroid_points(
    root: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lat_range: tuple[float, float] = (-15.0, 15.0),
) -> pd.DataFrame:
    """Read daily 20-minute MCS centroid CSV files over a requested interval."""
    root = Path(root)
    frames = []
    for day in pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end).ceil("D"), freq="D"):
        path = root / f"mcs_mask_{day:%Y%m%d}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, parse_dates=["time"])
        frame["centroid_lon"] = np.mod(frame.centroid_lon, 360.0)
        frame = frame[frame.centroid_lat.between(*lat_range)].copy()
        frame["source_month"] = frame.time.dt.strftime("%Y%m").astype(int)
        frame["mcs_event_key"] = frame.source_month.astype(str) + "_" + frame.global_track_id.astype(str)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def match_mcs_to_kelvin_phases(
    mcs_points: pd.DataFrame,
    kelvin_points: pd.DataFrame,
    max_time_hours: float = 12.0,
    max_lon_deg: float = 10.0,
) -> pd.DataFrame:
    """Match each MCS centroid sample to its nearest retained Kelvin ridge point."""
    if mcs_points.empty or kelvin_points.empty:
        return pd.DataFrame()
    kp = kelvin_points[kelvin_points.lifecycle_phase.isin(["growing", "decaying"])].copy()
    # Generate only the three potentially relevant calendar-day joins.  Unlike
    # merge_asof, this retains simultaneous points from every Kelvin track so
    # longitude, rather than row order, determines the best match.
    left = mcs_points.reset_index(drop=True).copy()
    left["mcs_sample_id"] = np.arange(len(left))
    left["join_day"] = left.time.dt.floor("D")
    expanded = pd.concat(
        [left.assign(join_day=left.join_day + pd.Timedelta(days=offset)) for offset in (-1, 0, 1)],
        ignore_index=True,
    )
    right = kp.rename(columns={"time": "kelvin_time", "lon": "kelvin_lon"})
    right["join_day"] = right.kelvin_time.dt.floor("D")
    matched = expanded.merge(right, on="join_day", how="inner")
    matched["abs_time_delta_h"] = (
        (matched.time - matched.kelvin_time).abs().dt.total_seconds() / 3600.0
    )
    matched = matched[matched.abs_time_delta_h <= max_time_hours].copy()
    matched["relative_lon"] = ((matched.centroid_lon - matched.kelvin_lon + 180.0) % 360.0) - 180.0
    matched = matched[matched.relative_lon.abs() <= max_lon_deg].copy()
    # One centroid sample can belong to only one ridge: prefer minimum temporal
    # offset, then minimum circular longitude offset, then the stronger ridge.
    matched = matched.sort_values(
        ["mcs_sample_id", "abs_time_delta_h", "relative_lon", "amp_std"],
        key=lambda col: col.abs() if col.name == "relative_lon" else col,
        ascending=[True, True, True, False],
    )
    return matched.drop_duplicates("mcs_sample_id").reset_index(drop=True)


def assign_mcs_event_phase(matches: pd.DataFrame) -> pd.DataFrame:
    """Assign each MCS event to the phase with most samples, then closest ridge."""
    if matches.empty:
        return pd.DataFrame()
    hits = (
        matches.groupby(["mcs_event_key", "lifecycle_phase", "track_id"])
        .agg(
            global_track_id=("global_track_id", "first"),
            source_month=("source_month", "first"),
            n_matched_points=("time", "size"),
            mean_abs_relative_lon=("relative_lon", lambda x: np.mean(np.abs(x))),
            max_local_mask_area_km2=("mask_area_km2", "max"),
        )
        .reset_index()
    )
    return (
        hits.sort_values(
            ["mcs_event_key", "n_matched_points", "mean_abs_relative_lon"],
            ascending=[True, False, True],
        )
        .drop_duplicates("mcs_event_key")
        .reset_index(drop=True)
    )


def add_mcs_summary(events: pd.DataFrame, summary_path: str | Path) -> pd.DataFrame:
    summary = pd.read_csv(summary_path, parse_dates=["start_time", "end_time"])
    summary = summary.query("mcs_flag == 1").copy()
    cols = [
        "source_month", "global_track_id", "duration_h", "max_pr_mm_h",
        "min_tb_K", "max_area_km2", "start_time", "end_time",
    ]
    return events.merge(summary[cols], on=["source_month", "global_track_id"], how="inner")


def compare_mcs_phases(
    events: pd.DataFrame,
    metrics: tuple[str, ...] = ("duration_h", "max_area_km2", "max_pr_mm_h", "min_tb_K"),
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Growing-minus-decaying effects with Kelvin-track clustered inference.

    Resampling and rank tests operate on per-Kelvin-track metric means, so many
    MCSs associated with one wave do not masquerade as independent waves.
    Event counts and raw event means remain in the output for interpretation.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        growing_events = events.loc[events.lifecycle_phase == "growing", ["track_id", metric]].dropna()
        decaying_events = events.loc[events.lifecycle_phase == "decaying", ["track_id", metric]].dropna()
        growing = growing_events.groupby("track_id")[metric].mean().to_numpy(float)
        decaying = decaying_events.groupby("track_id")[metric].mean().to_numpy(float)
        if len(growing) < 2 or len(decaying) < 2:
            continue
        boot = np.empty(n_boot)
        for i in range(n_boot):
            boot[i] = rng.choice(growing, len(growing), replace=True).mean() - rng.choice(decaying, len(decaying), replace=True).mean()
        test = mannwhitneyu(growing, decaying, alternative="two-sided")
        rows.append(
            {
                "metric": metric,
                "n_events_growing": len(growing_events),
                "n_events_decaying": len(decaying_events),
                "n_kelvin_tracks_growing": len(growing),
                "n_kelvin_tracks_decaying": len(decaying),
                "event_mean_growing": growing_events[metric].mean(),
                "event_mean_decaying": decaying_events[metric].mean(),
                "track_mean_growing": growing.mean(),
                "track_mean_decaying": decaying.mean(),
                "track_mean_difference": growing.mean() - decaying.mean(),
                "bootstrap_ci_low": np.quantile(boot, 0.025),
                "bootstrap_ci_high": np.quantile(boot, 0.975),
                "track_level_mannwhitney_p": test.pvalue,
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["fdr_bh_significant_0p05"] = _benjamini_hochberg(
            result.track_level_mannwhitney_p.to_numpy(), 0.05
        )
    return result


def _benjamini_hochberg(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    passed = ranked <= alpha * np.arange(1, len(ranked) + 1) / len(ranked)
    keep = np.zeros(len(ranked), dtype=bool)
    if passed.any():
        keep[: np.where(passed)[0].max() + 1] = True
    out = np.zeros(len(ranked), dtype=bool)
    out[order] = keep
    return out
