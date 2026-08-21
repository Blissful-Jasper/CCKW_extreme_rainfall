#!/usr/bin/env python3
"""Plot the 1980 MOAAP MCS-associated precipitation fraction."""

from __future__ import annotations

import argparse
import importlib.util
import os
import uuid
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import cartopy.crs as ccrs
import cmaps
import matplotlib.pyplot as plt
import xarray as xr


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--year", type=int, default=1980)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def load_basemap(project: Path):
    module_path = project.parent / "wave_tools" / "Xianpumap.py"
    spec = importlib.util.spec_from_file_location("wave_tools_xianpumap", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plotting helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.plot_western_pacific_basemap


def temporary_path(path: Path) -> Path:
    return path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    source_path = (
        project
        / "data"
        / "extreme_pre_20min"
        / f"pr_extreme_mcs_spatial_{args.year}.nc"
    )
    output_dir = (
        args.output_dir.resolve() if args.output_dir else project / "figures"
    )
    stem = f"moaap_mcs_precipitation_fraction_{args.year}"
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    with xr.open_dataset(source_path) as source:
        if str(source.attrs.get("analysis_version", "")) != "2":
            raise ValueError("annual statistics must have analysis_version=2")
        fraction = source["mcs_pr_fraction_pct"].sel(lat=slice(-15, 15)).load()
    fraction = fraction.rename("MCS-associated precipitation fraction")
    fraction.attrs.update(units="%")

    plot_western_pacific_basemap = load_basemap(project)
    fig, axis = plot_western_pacific_basemap(
        extent=[0, 360, -15, 15],
        save=False,
    )
    levels = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    contour = fraction.plot(
        ax=axis,
        cmap=cmaps.cmp_b2r,
        cbar_kwargs={
            "label": "MCS-associated precipitation fraction (%)",
            "shrink": 0.75,
            "orientation": "horizontal",
            "aspect": 40,
        },
        transform=ccrs.PlateCarree(),
        levels=levels,
        extend="max",
    )
    axis.set_aspect(2)
    axis.set_title(
        f"{args.year} MCS-associated precipitation fraction in CNTL",
        fontsize=20,
        pad=10,
    )
    axis.set_xlabel(" ", fontsize=16)
    axis.set_ylabel(" ", fontsize=16)
    contour.colorbar.set_ticks(levels)
    contour.colorbar.set_ticklabels(
        ["1", "10", "20", "30", "40", "50", "60", "70", "80", "90", ">90"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_tmp = temporary_path(png)
    pdf_tmp = temporary_path(pdf)
    try:
        fig.savefig(png_tmp, format="png", dpi=args.dpi, bbox_inches="tight")
        fig.savefig(pdf_tmp, format="pdf", dpi=args.dpi, bbox_inches="tight")
        os.replace(png_tmp, png)
        os.replace(pdf_tmp, pdf)
    finally:
        plt.close(fig)
        for path in (png_tmp, pdf_tmp):
            if path.exists():
                path.unlink()
    print(f"saved figure: {png}")
    print(f"saved figure: {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
