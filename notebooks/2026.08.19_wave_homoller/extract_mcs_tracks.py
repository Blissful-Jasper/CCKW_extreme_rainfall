"""
extract_mcs_tracks.py
======================
逐月提取 MCS track 的时空特征（质心经纬度、面积、平均/最大降水），
从 20-min MOAAP mask 文件（单一大文件，覆盖整个模拟期）+ 逐月存放的
20-min 降水文件中计算，用向量化组合键（time, track_id）一次性聚合，
避免逐时次 Python 循环。

关键设计:
1. MOAAP 的 global_track_id 在不同月份是各自从 1 开始编号的（非全局唯一），
   因此本脚本为每一行结果生成复合唯一键:
       unique_track_id = f"{experiment}_{year}{month:02d}_{track_id}"
   后续任何跨月 groupby 必须用这个复合键，不能直接用原始 track_id。
2. 每个月的处理完全独立（只依赖该月的降水文件 + mask 中对应时间切片），
   因此天然适合按月做 SLURM job array 并行。
3. mask 与降水的经纬度网格必须一致，脚本内会做一次性 assert 检查。

用法（单次调用，处理一个月）:
    python extract_mcs_tracks.py \
        --experiment CNTL --year 1980 --month 1 \
        --mask-file /path/to/cntl_mcs_mask_full.nc \
        --pr-root /path/to/PT20M_R02B08_hpz8_CDO/cntl \
        --out-dir /path/to/output/trajectory

配合 SLURM job array 时，由外部 shell 脚本把 SLURM_ARRAY_TASK_ID
映射成 (experiment, year, month) 后传入 --experiment/--year/--month。
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


OUTPUT_COLUMNS = {
    "experiment",
    "year",
    "month",
    "time",
    "raw_track_id",
    "center_lon",
    "center_lat",
    "area_km2",
    "mean_pr",
    "max_pr",
    "track_id",
}


def output_is_valid(path: Path) -> bool:
    """只读 Parquet footer，低成本判断已有月结果是否完整。"""
    if not path.is_file():
        return False

    try:
        parquet = pq.ParquetFile(path)
        missing = OUTPUT_COLUMNS.difference(parquet.schema.names)
        if missing:
            log.warning(f"已有输出缺少字段 {sorted(missing)}，将重新计算: {path}")
            return False
        if parquet.metadata.num_rows <= 0:
            log.warning(f"已有输出没有数据行，将重新计算: {path}")
            return False
    except Exception as exc:
        log.warning(f"已有输出无法读取，将重新计算: {path} ({exc})")
        return False

    return True


def write_parquet_atomic(df: pd.DataFrame, path: Path, attempts: int = 3) -> None:
    """原子写出，并在输出目录瞬时消失时重建目录后重试。"""
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")

    for attempt in range(1, attempts + 1):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(temporary, index=False)
            os.replace(temporary, path)
            return
        except FileNotFoundError:
            temporary.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            log.warning(
                f"输出路径在写入时不可用，正在重建后重试 "
                f"({attempt}/{attempts}): {path.parent}"
            )
            time.sleep(2)


# ----------------------------------------------------------------------
# 网格面积
# ----------------------------------------------------------------------
def gridcell_area(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """规则经纬网格的格点面积 (km^2)，返回 shape=(nlat, nlon)。"""
    R = 6371.0  # km
    dlat = np.deg2rad(np.abs(np.diff(lat).mean()))
    dlon = np.deg2rad(np.abs(np.diff(lon).mean()))
    lat_rad = np.deg2rad(lat)
    area_lat = R**2 * dlon * (
        np.sin(lat_rad + dlat / 2) - np.sin(lat_rad - dlat / 2)
    )
    return np.repeat(area_lat[:, None], len(lon), axis=1)


# ----------------------------------------------------------------------
# 核心：组合键一次性向量化聚合（替代逐时次循环）
# ----------------------------------------------------------------------
def vectorized_track_stats(
    mask_vals: np.ndarray,     # (T, ny, nx), int, 0 = 无 MCS
    pr_vals: np.ndarray,       # (T, ny, nx), float, mm/day 或 mm/h（按你的单位）
    area: np.ndarray,          # (ny, nx)
    lat_vals: np.ndarray,
    lon_vals: np.ndarray,
    time_vals: np.ndarray,
    experiment: str,
    year: int,
    month: int,
) -> pd.DataFrame:
    T, ny, nx = mask_vals.shape
    lat2d, lon2d = np.meshgrid(lat_vals, lon_vals, indexing="ij")

    valid = mask_vals > 0
    if not np.any(valid):
        log.warning(f"{experiment} {year}-{month:02d}: 该月没有任何有效 MCS 像元")
        return pd.DataFrame()

    ids_flat = mask_vals[valid].astype(np.int64)
    time_flat = np.broadcast_to(
        np.arange(T)[:, None, None], (T, ny, nx)
    )[valid]
    area_flat = np.broadcast_to(area, (T, ny, nx))[valid]
    lon_flat = np.broadcast_to(lon2d, (T, ny, nx))[valid]
    lat_flat = np.broadcast_to(lat2d, (T, ny, nx))[valid]
    pr_flat = pr_vals[valid]

    # 组合键: (time_idx, track_id) -> 紧凑索引，避免用原始 track_id
    # （可能数值范围很大但当前月实际只有几十个）直接做 bincount 索引造成内存浪费
    max_id = ids_flat.max()
    combo = time_flat.astype(np.int64) * (max_id + 1) + ids_flat
    uniq_combo, inv = np.unique(combo, return_inverse=True)
    n = len(uniq_combo)

    area_sum = np.bincount(inv, weights=area_flat, minlength=n)
    lon_sum = np.bincount(inv, weights=lon_flat * area_flat, minlength=n)
    lat_sum = np.bincount(inv, weights=lat_flat * area_flat, minlength=n)

    finite = np.isfinite(pr_flat)
    pr_sum = np.bincount(
        inv[finite], weights=(pr_flat * area_flat)[finite], minlength=n
    )
    pr_area_sum = np.bincount(inv[finite], weights=area_flat[finite], minlength=n)

    max_pr = np.full(n, -np.inf)
    np.maximum.at(max_pr, inv[finite], pr_flat[finite])
    max_pr[~np.isfinite(max_pr)] = np.nan

    time_ids = uniq_combo // (max_id + 1)
    raw_track_ids = uniq_combo % (max_id + 1)

    df = pd.DataFrame(
        {
            "experiment": experiment,
            "year": year,
            "month": month,
            "time": time_vals[time_ids],
            "raw_track_id": raw_track_ids,
            "center_lon": lon_sum / area_sum,
            "center_lat": lat_sum / area_sum,
            "area_km2": area_sum,
            "mean_pr": np.where(pr_area_sum > 0, pr_sum / pr_area_sum, np.nan),
            "max_pr": max_pr,
        }
    )

    # 关键：复合唯一 ID，防止跨月 raw_track_id 撞号
    df["track_id"] = (
        df["experiment"] + "_"
        + df["year"].astype(str)
        + df["month"].astype(str).str.zfill(2)
        + "_" + df["raw_track_id"].astype(str)
    )
    return df


# ----------------------------------------------------------------------
# 单月提取：打开该月降水文件 + 从大 mask 文件切出同期时间段
# ----------------------------------------------------------------------
def extract_month(
    experiment: str,
    year: int,
    month: int,
    mask_file: Path,
    pr_root: Path,
    lat_range: tuple[float, float] = (-15, 15),
    lon_range: tuple[float, float] = (0, 360),
) -> pd.DataFrame:
    start = f"{year}-{month:02d}-01"
    end = pd.Timestamp(start) + pd.offsets.MonthEnd(1) + pd.Timedelta("23:59:59")

    pr_files = sorted(glob.glob(str(pr_root / f"{year}" / f"{month:02d}" / "*.nc")))
    if not pr_files:
        log.warning(f"未找到降水文件: {pr_root}/{year}/{month:02d}/*.nc，跳过该月")
        return pd.DataFrame()

    pr = (
        xr.open_mfdataset(pr_files, combine="by_coords", chunks={"time": 144})["pr"]
        .sel(lat=slice(*lat_range), lon=slice(*lon_range), time=slice(start, end))
    )

    mask_full = xr.open_dataset(mask_file, chunks={"time": 144})["mcs_mask"]
    mask = mask_full.sel(
        lat=slice(*lat_range), lon=slice(*lon_range), time=slice(start, end)
    )

    # 网格一致性检查（mask 与降水是两套独立存储的文件）
    if not (
        np.allclose(mask.lat.values, pr.lat.values)
        and np.allclose(mask.lon.values, pr.lon.values)
    ):
        raise ValueError(
            f"{experiment} {year}-{month:02d}: mask 与降水的经纬度网格不一致，"
            "请检查两套数据是否用了同一 regrid 网格。"
        )

    # 时间坐标可能有秒级/舍入误差，做一次容差对齐
    if not np.array_equal(pr.time.values, mask.time.values):
        log.info(f"{experiment} {year}-{month:02d}: 时间坐标不完全一致，执行 nearest 对齐")
        mask = mask.reindex(time=pr.time, method="nearest", tolerance=pd.Timedelta("1min"))

    log.info(f"{experiment} {year}-{month:02d}: 载入降水+mask 到内存 ...")
    pr_vals = pr.compute().values
    mask_vals = mask.compute().values

    area = gridcell_area(mask.lat.values, mask.lon.values)

    df = vectorized_track_stats(
        mask_vals, pr_vals, area,
        mask.lat.values, mask.lon.values, mask.time.values,
        experiment, year, month,
    )
    log.info(f"{experiment} {year}-{month:02d}: 提取到 {df['track_id'].nunique() if len(df) else 0} 条独立 track")
    return df


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="逐月提取 MCS 轨迹特征")
    parser.add_argument("--experiment", required=True, choices=["CNTL", "P4K"])
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--month", required=True, type=int)
    parser.add_argument("--mask-file", required=True, type=Path)
    parser.add_argument("--pr-root", required=True, type=Path,
                         help="降水根目录，其下应有 <year>/<month>/*.nc 结构")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--lat-min", type=float, default=-15)
    parser.add_argument("--lat-max", type=float, default=15)
    parser.add_argument("--lon-min", type=float, default=0)
    parser.add_argument("--lon-max", type=float, default=360)
    parser.add_argument("--overwrite", action="store_true",
                        help="即使已有有效的月输出也强制重新计算")
    args = parser.parse_args()

    out_path = args.out_dir / f"trajectory_{args.experiment}_{args.year}{args.month:02d}.parquet"
    if not args.overwrite and output_is_valid(out_path):
        log.info(f"已有有效结果，跳过: {out_path}")
        return 0

    df = extract_month(
        experiment=args.experiment,
        year=args.year,
        month=args.month,
        mask_file=args.mask_file,
        pr_root=args.pr_root,
        lat_range=(args.lat_min, args.lat_max),
        lon_range=(args.lon_min, args.lon_max),
    )

    if len(df):
        write_parquet_atomic(df, out_path)
        log.info(f"已保存: {out_path} ({len(df)} 行)")
    else:
        log.warning(f"{args.experiment} {args.year}-{args.month:02d}: 无有效数据，未写出文件")

    return 0


if __name__ == "__main__":
    sys.exit(main())
