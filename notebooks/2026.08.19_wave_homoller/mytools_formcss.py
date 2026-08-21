import os
import glob

import numpy as np
import xarray as xr
from dask import compute
from tqdm import tqdm
from pathlib import Path
import pandas as pd
# ============================================================
# 基础设置
# ============================================================
# ============================================================
# 处理单个月
# ============================================================
PROJECT = Path(
    "/work/mh1498/m301257/code_extreme_event"
)
OUTPUT_ROOT = (
    PROJECT
    / "data/MCSs_tracking_Moaap/trajectory_pacific/cntl"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)
YEAR = 1980
EXPERIMENT = "cntl"

PR_ROOT = Path(
    "/work/mh1498/m301257/code_extreme_event/data/mcs_input/cntl/"
    "PT20M_R02B08_hpz8_CDO"
)

MCS_ROOT = (
    PROJECT
    / "data/MCSs_tracking_Moaap/combined/cntl/monthly_masks"
)

def gridcell_area(lat, lon):
    """
    Grid-cell area for a regular lat-lon grid.
    Return km2.
    """

    R = 6371.0  # km

    dlat = np.deg2rad(
        np.abs(np.diff(lat).mean())
    )

    dlon = np.deg2rad(
        np.abs(np.diff(lon).mean())
    )

    lat_rad = np.deg2rad(lat)

    area_lat = (
        R**2
        * dlon
        * (
            np.sin(lat_rad + dlat / 2)
            - np.sin(lat_rad - dlat / 2)
        )
    )

    area = np.repeat(
        area_lat[:, None],
        len(lon),
        axis=1,
    )

    return area

def process_one_month(
    year,
    month,
    area,
    overwrite=False,
):

    print("\n" + "=" * 70)
    print(f"Processing {year}-{month:02d}")
    print("=" * 70)

    # 每个月对应一个独立输出文件；在读取大文件前先检查。
    output_file = (
        OUTPUT_ROOT
        / (
            f"{EXPERIMENT}_mcs_trajectory_"
            f"{year}{month:02d}.parquet"
        )
    )

    if output_file.is_file() and not overwrite:
        try:
            # 只读取 Parquet 元数据/空列，确认文件不是残缺文件。
            pd.read_parquet(output_file, columns=[])
        except Exception as exc:
            print(
                f"Existing output is invalid; recomputing: {output_file}\n"
                f"Reason: {exc}"
            )
        else:
            print(f"Already completed; skipping: {output_file}")
            return None

    # --------------------------------------------------------
    # 时间范围
    # --------------------------------------------------------

    month_start = pd.Timestamp(
        year=year,
        month=month,
        day=1,
    )

    month_end = (
        month_start
        + pd.offsets.MonthBegin(1)
    )

    # xarray slice 是包含右端点的，
    # 所以这里减 1 ns，避免把下个月 1 日包括进来
    month_last = (
        month_end
        - pd.Timedelta("1ns")
    )

    # ========================================================
    # 1. precipitation
    # ========================================================

    pr_dir = (
        PR_ROOT
        / f"{year}"
        / f"{month:02d}"
    )

    pr_files = sorted(
        glob.glob(
            str(pr_dir / "*.nc")
        )
    )

    if len(pr_files) == 0:
        print(
            f"No precipitation files found: {pr_dir}"
        )
        return None

    print(
        f"Number of precipitation files: {len(pr_files)}"
    )

    pr_ds = xr.open_mfdataset(
        pr_files,
        combine="by_coords",
        chunks={
            "time": 72,
        },
    )

    pr = (
        pr_ds["pr"]
        .sel(
            lat=slice(-15, 15.01),
            lon=slice(90, 350.01),
            time=slice(
                month_start,
                month_last,
            ),
        )
    )

    # ========================================================
    # 2. MCS mask
    # ========================================================

    mask_file = (
        MCS_ROOT
        / f"cntl_mcs_mask_{year}{month:02d}.nc"
    )

    if not mask_file.exists():

        print(
            f"MCS mask not found: {mask_file}"
        )

        pr_ds.close()

        return None

    mcs_ds = xr.open_dataset(
        mask_file,
        chunks={
            "time": 72,
            "lat": 72,
            "lon": 3600,
        },
    )

    mask = (
        mcs_ds["mcs_mask"]
        .sel(
            lat=slice(-15, 15.01),
            lon=slice(90, 350.01),
            time=slice(
                month_start,
                month_last,
            ),
        )
    )

    print("mask:")
    print(mask)

    print("precipitation:")
    print(pr)

    # ========================================================
    # 3. 时间严格对齐
    # ========================================================

    mask, pr = xr.align(
        mask,
        pr,
        join="inner",
    )

    print(
        "Number of common timesteps:",
        mask.sizes["time"],
    )

    if mask.sizes["time"] == 0:

        print("No common time!")

        pr_ds.close()
        mcs_ds.close()

        return None

    # ========================================================
    # 4. 经纬度二维网格
    # ========================================================

    lat2d, lon2d = np.meshgrid(
        mask.lat.values,
        mask.lon.values,
        indexing="ij",
    )

    # ========================================================
    # 5. area
    # ========================================================

    # 如果 area 本身就是 numpy，并且已经裁剪到
    # -10~10, 180~300，可以直接使用
    if isinstance(area, xr.DataArray):

        area_selected = area.sel(
            lat=mask.lat,
            lon=mask.lon,
        )

        area_np = area_selected.values

    else:

        area_np = np.asarray(area)

    # 检查空间尺寸
    if area_np.shape != mask.shape[-2:]:

        raise ValueError(
            f"""
            Area shape does not match mask.

            area:
            {area_np.shape}

            mask spatial shape:
            {mask.shape[-2:]}
            """
        )

    # ========================================================
    # 6. 一次将整个月加载到内存
    # ========================================================

    print(
        "Loading monthly mask and precipitation into memory..."
    )

    mask_loaded, pr_loaded = compute(
        mask,
        pr,
    )

    mask_np = mask_loaded.values
    pr_np = pr_loaded.values

    times = mask_loaded.time.values

    print(
        "mask_np:",
        mask_np.shape,
        mask_np.dtype,
    )

    print(
        "pr_np:",
        pr_np.shape,
        pr_np.dtype,
    )

    # ========================================================
    # 7. 每个 timestep 计算 MCS 属性
    # ========================================================

    records = []

    for it, time in tqdm(
        enumerate(times),
        total=len(times),
        desc=f"{year}-{month:02d}",
    ):

        labels = mask_np[it]

        valid = (
            np.isfinite(labels)
            & (labels > 0)
        )

        if not np.any(valid):
            continue

        # ----------------------------------------------------
        # MCS ID
        # ----------------------------------------------------

        ids = labels[valid].astype(
            np.int64
        )

        area_valid = area_np[valid]

        lon_valid = lon2d[valid]

        lat_valid = lat2d[valid]

        max_id = ids.max()

        # ====================================================
        # MCS footprint area
        # ====================================================

        area_sum = np.bincount(
            ids,
            weights=area_valid,
            minlength=max_id + 1,
        )

        # ====================================================
        # 面积加权质心
        # ====================================================

        lon_sum = np.bincount(
            ids,
            weights=(
                lon_valid
                * area_valid
            ),
            minlength=max_id + 1,
        )

        lat_sum = np.bincount(
            ids,
            weights=(
                lat_valid
                * area_valid
            ),
            minlength=max_id + 1,
        )

        # ====================================================
        # precipitation
        # ====================================================

        pr_t = pr_np[it]

        pr_valid = pr_t[valid]

        finite_pr = np.isfinite(
            pr_valid
        )

        ids_pr = ids[
            finite_pr
        ]

        pr_valid_finite = (
            pr_valid[
                finite_pr
            ]
        )

        area_valid_finite = (
            area_valid[
                finite_pr
            ]
        )

        # ====================================================
        # 面积加权平均降水
        # ====================================================

        pr_sum = np.bincount(
            ids_pr,
            weights=(
                pr_valid_finite
                * area_valid_finite
            ),
            minlength=max_id + 1,
        )

        pr_area_sum = np.bincount(
            ids_pr,
            weights=area_valid_finite,
            minlength=max_id + 1,
        )

        # ====================================================
        # footprint 最大降水
        # ====================================================

        max_pr_array = np.full(
            max_id + 1,
            -np.inf,
            dtype=np.float64,
        )

        if len(ids_pr) > 0:

            np.maximum.at(
                max_pr_array,
                ids_pr,
                pr_valid_finite,
            )

        max_pr_array[
            ~np.isfinite(
                max_pr_array
            )
        ] = np.nan

        # ====================================================
        # 当前时次存在的 MCS
        # ====================================================

        present_ids = np.unique(
            ids
        )

        # ----------------------------------------------------
        # 面积
        # ----------------------------------------------------

        track_area = (
            area_sum[
                present_ids
            ]
        )

        # ----------------------------------------------------
        # centroid
        # ----------------------------------------------------

        centroid_lon = (
            lon_sum[
                present_ids
            ]
            / track_area
        )

        centroid_lat = (
            lat_sum[
                present_ids
            ]
            / track_area
        )

        # ----------------------------------------------------
        # mean precipitation
        # ----------------------------------------------------

        mean_pr_array = np.full(
            len(present_ids),
            np.nan,
            dtype=np.float64,
        )

        good = (
            pr_area_sum[
                present_ids
            ]
            > 0
        )

        mean_pr_array[
            good
        ] = (
            pr_sum[
                present_ids[
                    good
                ]
            ]
            /
            pr_area_sum[
                present_ids[
                    good
                ]
            ]
        )

        # ----------------------------------------------------
        # max precipitation
        # ----------------------------------------------------

        max_pr_values = (
            max_pr_array[
                present_ids
            ]
        )

        # ====================================================
        # 存储
        # ====================================================

        timestamp = pd.Timestamp(
            time
        )

        records.extend(

            {
                "experiment": EXPERIMENT,

                "year": year,
                "month": month,

                # MOAAP 原始 track ID
                "track_id": int(
                    track_id
                ),

                # 非常重要：
                # 跨月份唯一 MCS ID
                "unique_track_id":
                    (
                        f"{EXPERIMENT}_"
                        f"{year}"
                        f"{month:02d}_"
                        f"{int(track_id)}"
                    ),

                "time": timestamp,

                "center_lon": float(
                    clon
                ),

                "center_lat": float(
                    clat
                ),

                "area_km2": float(
                    tarea
                ),

                "mean_pr": float(
                    mpr
                ),

                "max_pr": float(
                    mxpr
                ),

            }

            for (
                track_id,
                clon,
                clat,
                tarea,
                mpr,
                mxpr,
            )

            in zip(
                present_ids,
                centroid_lon,
                centroid_lat,
                track_area,
                mean_pr_array,
                max_pr_values,
            )
        )

    # ========================================================
    # DataFrame
    # ========================================================

    trajectory = pd.DataFrame(
        records
    )

    # --------------------------------------------------------
    # 排序
    # --------------------------------------------------------

    if len(trajectory) > 0:

        trajectory = (
            trajectory
            .sort_values(
                [
                    "time",
                    "unique_track_id",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    # ========================================================
    # 保存该月
    # ========================================================

    # 先写临时文件，再原子替换正式文件。程序中断时不会把
    # 不完整的 Parquet 误当成已完成结果。
    temporary_output = output_file.with_name(
        f".{output_file.name}.tmp.{os.getpid()}"
    )

    trajectory.to_parquet(
        temporary_output,
        index=False,
    )
    os.replace(temporary_output, output_file)

    print(
        f"\nSaved: {output_file}"
    )

    print(
        "Number of trajectory records:",
        len(trajectory),
    )

    if len(trajectory) > 0:

        print(
            "Number of MCS tracks:",
            trajectory[
                "unique_track_id"
            ].nunique(),
        )

        print(
            "Time:",
            trajectory.time.min(),
            "->",
            trajectory.time.max(),
        )

    # ========================================================
    # 释放文件
    # ========================================================

    pr_ds.close()
    mcs_ds.close()

    del mask_np
    del pr_np
    del mask_loaded
    del pr_loaded

    return trajectory