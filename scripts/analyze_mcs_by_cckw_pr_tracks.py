"""Assign MCS events to tracked precipitation CCKW trajectories."""

from __future__ import annotations

import argparse
import os
import site
import sys
from pathlib import Path

USER_SITE = site.getusersitepackages()
if USER_SITE in sys.path:
    sys.path.remove(USER_SITE)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
sys.modules["numexpr"] = None
sys.modules["bottleneck"] = None

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


PROJECT = Path("/work/mh1498/m301257/code_extreme_event")
DEFAULT_CCKW_DIR = PROJECT / "outputs/cckw_pr_tracks_cntl_1980_sigma12"
DEFAULT_MCS_ROOT = PROJECT / "notebooks/CCKW_MCS_extreme_phase_1980/cache/cntl_mcs_object_time_mcsflag_1980"
DEFAULT_MCS_SUMMARY = PROJECT / "data/MCSs_tracking_Moaap/combined/cntl/cntl_monthly_tracks_combined.csv"
DEFAULT_OUT_DIR = PROJECT / "outputs/mcs_by_cckw_pr_tracks_cntl_1980_sigma12"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize MCS features inside tracked CCKW precipitation events.")
    parser.add_argument("--cckw-dir", type=Path, default=DEFAULT_CCKW_DIR)
    parser.add_argument("--mcs-root", type=Path, default=DEFAULT_MCS_ROOT)
    parser.add_argument("--mcs-summary", type=Path, default=DEFAULT_MCS_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--lat-min", type=float, default=-10.0)
    parser.add_argument("--lat-max", type=float, default=10.0)
    parser.add_argument("--lon-min", type=float, default=150.0)
    parser.add_argument("--lon-max", type=float, default=300.0)
    parser.add_argument("--delta-lon", type=float, default=10.0)
    parser.add_argument("--min-mcs-points", type=int, default=3)
    parser.add_argument("--min-points-in-cckw", type=int, default=1)
    return parser.parse_args()


def read_cckw_tracks(cckw_dir: Path, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read CCKW point and summary tables from a tracking output directory.

    Inputs:
        cckw_dir: directory containing tracked CCKW precipitation CSV files.
        year: year suffix used in the filenames.

    Outputs:
        points: one row per daily CCKW trajectory point.
        summary: one row per retained CCKW trajectory.
    """
    points = pd.read_csv(cckw_dir / f"tracked_cckw_pr_points_{year}.csv", parse_dates=["time"])
    summary = pd.read_csv(
        cckw_dir / f"tracked_cckw_pr_summary_{year}.csv",
        parse_dates=["enhancement_time", "suppression_time"],
    )
    points["sample_date"] = points["time"].dt.floor("D")
    return points, summary


def read_mcs_points(args: argparse.Namespace, cckw_points: pd.DataFrame) -> pd.DataFrame:
    """Read daily MCS centroid points near the CCKW track domain.

    Inputs:
        args: analysis parameters, including MCS directory and domain.
        cckw_points: CCKW points used only to limit the date range read.

    Output:
        DataFrame with MCS centroid samples and a month-aware event key.
    """
    if cckw_points.empty:
        return pd.DataFrame()

    frames = []
    start = cckw_points["sample_date"].min()
    end = cckw_points["sample_date"].max()
    lon_min = args.lon_min - args.delta_lon
    lon_max = args.lon_max + args.delta_lon

    for day in pd.date_range(start, end, freq="D"):
        path = args.mcs_root / f"mcs_mask_{day:%Y%m%d}.csv"
        if not path.exists():
            continue
        daily = pd.read_csv(path, parse_dates=["time"])
        daily["centroid_lon"] = np.mod(daily["centroid_lon"], 360.0)
        daily = daily[
            daily["centroid_lat"].between(args.lat_min, args.lat_max)
            & daily["centroid_lon"].between(lon_min, lon_max)
        ].copy()
        if daily.empty:
            continue
        daily["sample_date"] = daily["time"].dt.floor("D")
        daily["source_month"] = daily["time"].dt.strftime("%Y%m").astype(int)
        daily["mcs_event_key"] = daily["source_month"].astype(str) + "_" + daily["global_track_id"].astype(str)
        frames.append(daily)

    if not frames:
        return pd.DataFrame()

    points = pd.concat(frames, ignore_index=True)
    counts = points.groupby("mcs_event_key").size()
    points = points[points["mcs_event_key"].isin(counts[counts >= args.min_mcs_points].index)].copy()
    return points.reset_index(drop=True)


def add_mcs_metadata(mcs_points: pd.DataFrame, summary_path: Path, year: int) -> pd.DataFrame:
    """Attach duration, area, precipitation, and brightness-temperature metrics.

    Inputs:
        mcs_points: centroid samples with global_track_id and source_month.
        summary_path: combined monthly MCS summary CSV.
        year: source year.

    Output:
        MCS points with event metrics merged by source_month and global_track_id.
    """
    if mcs_points.empty:
        return mcs_points

    summary = pd.read_csv(summary_path, parse_dates=["start_time", "end_time"])
    summary = summary.query("source_year == @year and mcs_flag == 1").copy()
    keep_cols = [
        "source_month",
        "global_track_id",
        "start_time",
        "end_time",
        "duration_h",
        "max_area_km2",
        "max_pr_mm_h",
        "min_tb_K",
    ]
    out = mcs_points.merge(summary[keep_cols], on=["source_month", "global_track_id"], how="left")
    return out.dropna(subset=["duration_h", "max_area_km2", "max_pr_mm_h", "min_tb_K"]).reset_index(drop=True)


def match_mcs_points_to_cckw_tracks(
    mcs_points: pd.DataFrame, cckw_points: pd.DataFrame, delta_lon: float
) -> pd.DataFrame:
    """Match MCS centroid samples to CCKW trajectories on the same day.

    Inputs:
        mcs_points: MCS centroid samples with sample_date and centroid_lon.
        cckw_points: daily CCKW trajectory points with sample_date and lon.
        delta_lon: maximum absolute longitude separation from the CCKW center.

    Output:
        Point-level matches; one MCS point may match more than one nearby CCKW track.
    """
    if mcs_points.empty or cckw_points.empty:
        return pd.DataFrame()

    cckw_cols = [
        "track_id",
        "sample_date",
        "time",
        "lon",
        "filtered_pr_mm_day",
        "raw_pr_mm_day",
    ]
    matches = mcs_points.merge(
        cckw_points[cckw_cols],
        on="sample_date",
        how="inner",
        suffixes=("_mcs", "_cckw"),
    )
    matches["relative_lon"] = matches["centroid_lon"] - matches["lon"]
    matches["abs_relative_lon"] = matches["relative_lon"].abs()
    matches = matches[matches["abs_relative_lon"] <= delta_lon].copy()
    return matches.reset_index(drop=True)


def assign_mcs_events_to_cckw_tracks(matches: pd.DataFrame, min_points_in_cckw: int) -> pd.DataFrame:
    """Assign each MCS event to its best-overlap CCKW trajectory.

    Inputs:
        matches: point-level MCS/CCKW matches.
        min_points_in_cckw: minimum number of matched centroid samples.

    Output:
        One row per MCS event assigned to one CCKW track.
    """
    if matches.empty:
        return pd.DataFrame()

    hits = (
        matches.groupby(["mcs_event_key", "track_id"])
        .agg(
            global_track_id=("global_track_id", "first"),
            source_month=("source_month", "first"),
            n_points_in_cckw=("time_mcs", "size"),
            first_match_time=("time_mcs", "min"),
            last_match_time=("time_mcs", "max"),
            mean_abs_relative_lon=("abs_relative_lon", "mean"),
            min_abs_relative_lon=("abs_relative_lon", "min"),
            mean_mask_area_km2=("mask_area_km2", "mean"),
            max_mask_area_km2=("mask_area_km2", "max"),
            duration_h=("duration_h", "first"),
            max_area_km2=("max_area_km2", "first"),
            max_pr_mm_h=("max_pr_mm_h", "first"),
            min_tb_K=("min_tb_K", "first"),
            mcs_start_time=("start_time", "first"),
            mcs_end_time=("end_time", "first"),
        )
        .reset_index()
    )
    hits = hits[hits["n_points_in_cckw"] >= min_points_in_cckw].copy()
    if hits.empty:
        return hits
    hits = hits.sort_values(
        ["mcs_event_key", "n_points_in_cckw", "mean_abs_relative_lon", "max_area_km2"],
        ascending=[True, False, True, False],
    )
    return hits.drop_duplicates("mcs_event_key", keep="first").reset_index(drop=True)


def summarize_mcs_by_cckw_track(assignments: pd.DataFrame, cckw_summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate assigned MCS features within each CCKW event.

    Inputs:
        assignments: one row per MCS event assigned to a CCKW track.
        cckw_summary: one row per tracked CCKW trajectory.

    Output:
        Track-level table with CCKW properties plus MCS counts and feature means.
    """
    if assignments.empty:
        return cckw_summary.copy()

    metrics = (
        assignments.groupby("track_id")
        .agg(
            n_mcs=("mcs_event_key", "nunique"),
            total_mcs_points_in_cckw=("n_points_in_cckw", "sum"),
            mean_mcs_duration_h=("duration_h", "mean"),
            median_mcs_duration_h=("duration_h", "median"),
            mean_mcs_max_area_km2=("max_area_km2", "mean"),
            median_mcs_max_area_km2=("max_area_km2", "median"),
            mean_mcs_max_pr_mm_h=("max_pr_mm_h", "mean"),
            median_mcs_max_pr_mm_h=("max_pr_mm_h", "median"),
            mean_mcs_min_tb_K=("min_tb_K", "mean"),
            median_mcs_min_tb_K=("min_tb_K", "median"),
            mean_abs_relative_lon=("mean_abs_relative_lon", "mean"),
        )
        .reset_index()
    )
    out = cckw_summary.merge(metrics, on="track_id", how="left")
    out["n_mcs"] = out["n_mcs"].fillna(0).astype(int)
    out["total_mcs_points_in_cckw"] = out["total_mcs_points_in_cckw"].fillna(0).astype(int)
    return out


def compare_matched_unmatched_events(mcs_points: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Compare event metrics for MCSs assigned and not assigned to CCKW tracks.

    Inputs:
        mcs_points: all MCS centroid samples in the analysis domain.
        assignments: MCS events assigned to CCKW tracks.

    Output:
        Summary table by group: inside tracked CCKW event vs outside.
    """
    event_metrics = (
        mcs_points.sort_values("time")
        .drop_duplicates("mcs_event_key")
        [
            [
                "mcs_event_key",
                "duration_h",
                "max_area_km2",
                "max_pr_mm_h",
                "min_tb_K",
                "start_time",
                "end_time",
            ]
        ]
        .copy()
    )
    matched = set(assignments["mcs_event_key"]) if not assignments.empty else set()
    event_metrics["group"] = np.where(
        event_metrics["mcs_event_key"].isin(matched),
        "inside_tracked_cckw",
        "outside_tracked_cckw",
    )

    rows = []
    for group, data in event_metrics.groupby("group"):
        row = {"group": group, "n_mcs": int(len(data))}
        for metric in ["duration_h", "max_area_km2", "max_pr_mm_h", "min_tb_K"]:
            row[f"mean_{metric}"] = float(data[metric].mean())
            row[f"median_{metric}"] = float(data[metric].median())
        rows.append(row)
    return pd.DataFrame(rows), event_metrics


def effect_size_table(event_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute inside-vs-outside differences, effect sizes, and p-values.

    Inputs:
        event_metrics: one row per MCS event with group and feature columns.

    Output:
        One row per feature with means, medians, Cohen's d, Mann-Whitney p,
        and Welch t-test p.
    """
    if event_metrics.empty or "group" not in event_metrics:
        return pd.DataFrame()

    rows = []
    for metric in ["duration_h", "max_area_km2", "max_pr_mm_h", "min_tb_K"]:
        inside = event_metrics.loc[event_metrics["group"] == "inside_tracked_cckw", metric].dropna().values
        outside = event_metrics.loc[event_metrics["group"] == "outside_tracked_cckw", metric].dropna().values
        if inside.size == 0 or outside.size == 0:
            continue
        pooled = np.sqrt(
            ((inside.size - 1) * inside.var(ddof=1) + (outside.size - 1) * outside.var(ddof=1))
            / (inside.size + outside.size - 2)
        )
        rows.append(
            {
                "metric": metric,
                "n_inside": int(inside.size),
                "n_outside": int(outside.size),
                "mean_inside": float(inside.mean()),
                "mean_outside": float(outside.mean()),
                "median_inside": float(np.median(inside)),
                "median_outside": float(np.median(outside)),
                "mean_diff_inside_minus_outside": float(inside.mean() - outside.mean()),
                "cohen_d": float((inside.mean() - outside.mean()) / pooled) if pooled > 0 else np.nan,
                "mannwhitney_p": float(mannwhitneyu(inside, outside, alternative="two-sided").pvalue),
                "welch_t_p": float(ttest_ind(inside, outside, equal_var=False).pvalue),
            }
        )
    return pd.DataFrame(rows)


def plot_mcs_feature_comparison(event_metrics: pd.DataFrame, track_metrics: pd.DataFrame, out_dir: Path) -> None:
    """Plot matched-vs-unmatched event distributions and CCKW-track MCS counts.

    Inputs:
        event_metrics: one row per MCS event with group label.
        track_metrics: one row per CCKW track with n_mcs.
        out_dir: output directory.

    Output:
        Writes PNG figures.
    """
    if event_metrics.empty:
        return

    specs = [
        ("duration_h", "MCS duration (h)"),
        ("max_area_km2", "MCS max area (km$^2$)"),
        ("max_pr_mm_h", "MCS max precipitation (mm h$^{-1}$)"),
        ("min_tb_K", "MCS min Tb (K)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    groups = ["outside_tracked_cckw", "inside_tracked_cckw"]
    colors = ["0.7", "tab:red"]
    for ax, (metric, label) in zip(axes.flat, specs):
        values = [event_metrics.loc[event_metrics["group"] == group, metric].dropna() for group in groups]
        bp = ax.boxplot(values, patch_artist=True, showfliers=False, labels=["outside", "inside"])
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_ylabel(label)
        ax.set_title(label)
    fig.savefig(out_dir / "mcs_features_inside_vs_outside_tracked_cckw.png", dpi=220, bbox_inches="tight")

    if not track_metrics.empty:
        fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        ax.hist(track_metrics["n_mcs"], bins=np.arange(track_metrics["n_mcs"].max() + 2) - 0.5, color="tab:blue", alpha=0.8)
        ax.set_xlabel("MCS events assigned per CCKW track")
        ax.set_ylabel("Number of CCKW tracks")
        ax.set_title("MCS occurrence within tracked CCKW precipitation events")
        fig.savefig(out_dir / "mcs_count_per_tracked_cckw.png", dpi=220, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cckw_points, cckw_summary = read_cckw_tracks(args.cckw_dir, args.year)
    mcs_points = read_mcs_points(args, cckw_points)
    mcs_points = add_mcs_metadata(mcs_points, args.mcs_summary, args.year)
    point_matches = match_mcs_points_to_cckw_tracks(mcs_points, cckw_points, args.delta_lon)
    assignments = assign_mcs_events_to_cckw_tracks(point_matches, args.min_points_in_cckw)
    track_metrics = summarize_mcs_by_cckw_track(assignments, cckw_summary)
    group_summary, event_metrics = compare_matched_unmatched_events(mcs_points, assignments)
    effects = effect_size_table(event_metrics)

    mcs_points.to_csv(args.out_dir / f"mcs_points_in_cckw_domain_{args.year}.csv", index=False)
    point_matches.to_csv(args.out_dir / f"mcs_point_matches_to_cckw_pr_tracks_{args.year}.csv", index=False)
    assignments.to_csv(args.out_dir / f"mcs_events_assigned_to_cckw_pr_tracks_{args.year}.csv", index=False)
    track_metrics.to_csv(args.out_dir / f"cckw_pr_track_mcs_metrics_{args.year}.csv", index=False)
    group_summary.to_csv(args.out_dir / f"mcs_features_inside_vs_outside_tracked_cckw_{args.year}.csv", index=False)
    event_metrics.to_csv(args.out_dir / f"mcs_event_metrics_inside_vs_outside_tracked_cckw_{args.year}.csv", index=False)
    effects.to_csv(args.out_dir / f"mcs_inside_vs_outside_effect_sizes_{args.year}.csv", index=False)
    plot_mcs_feature_comparison(event_metrics, track_metrics, args.out_dir)

    print(f"CCKW tracks: {len(cckw_summary)}")
    print(f"MCS events in domain: {event_metrics['mcs_event_key'].nunique() if not event_metrics.empty else 0}")
    print(f"MCS events assigned to CCKW tracks: {len(assignments)}")
    print(f"CCKW tracks with >=1 MCS: {int((track_metrics['n_mcs'] > 0).sum()) if not track_metrics.empty else 0}")
    print(group_summary.round(2).to_string(index=False))
    print(effects.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
