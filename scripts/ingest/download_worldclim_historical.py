"""
Build a baseline period from WorldClim's historical monthly weather.

WorldClim 2.1 publishes monthly minimum and maximum temperature and
precipitation for every month of 1960-2021 (CRU-TS 4.06, downscaled onto the
same 10′ grid as its 1970-2000 normals; over 1970-2000, 90% of land cells
agree with those normals within about 0.1 °C). This script averages each
calendar month over a chosen period and writes 36 monthly normals that
WorldClimHistoricalProvider reads.

The default, 1981-2000, is one of FAO GAEZ v5's historical periods (the other
is 2001-2020) and the baseline every run uses unless told otherwise.

Usage:
    python scripts/ingest/download_worldclim_historical.py --period 1981-2000

Downloads about 1.2 GB per period (decade archives, deleted afterwards) and
keeps about 110 MB in data/worldclim/10m/<period>/.
"""

import argparse
import re
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from groundshift.core.envelope.worldclim_monthly_provider import (
    HISTORICAL_LAST_YEAR as _LAST_YEAR,
)
from groundshift.core.envelope.worldclim_monthly_provider import (
    parse_period as _parse_period,
)

_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m"
_VARIABLES = ("tmin", "tmax", "prec")
DATA_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"

# Written into every output file; WorldClimHistoricalProvider checks it.
SOURCE_TAG = "WorldClim 2.1 historical monthly weather (CRU-TS 4.06)"


def _decades(start: int, end: int) -> list[str]:
    # WorldClim's archives hold one decade each; the last holds 2020-2021.
    labels = []
    for first in range(start - start % 10, end + 1, 10):
        last = min(first + 9, _LAST_YEAR)
        labels.append(f"{first}-{last}")
    return labels


def _decade_zip_url(variable: str, decade: str) -> str:
    return f"{_BASE_URL}/wc2.1_cruts4.06_10m_{variable}_{decade}.zip"


def _year_month(member: str) -> tuple[int, int]:
    match = re.search(r"_(\d{4})-(\d{2})\.tif$", member)
    if not match:
        raise ValueError(f"Not a WorldClim monthly file name: {member}")
    return int(match[1]), int(match[2])


def _monthly_means(
    grids: Iterable[tuple[tuple[int, int], np.ndarray]], start: int, end: int
) -> dict[int, np.ndarray]:
    # Streams the grids: holds one running sum per calendar month, not every
    # year. A cell missing in any year stays missing (NaN propagates).
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for (year, month), grid in grids:
        if not start <= year <= end:
            continue
        sums[month] = sums[month] + grid if month in sums else grid.astype("float64")
        counts[month] = counts.get(month, 0) + 1
    return {month: sums[month] / counts[month] for month in sums}


def _read_members(zip_paths: list[Path], profile_out: dict):
    """Yield ((year, month), grid) for each monthly GeoTIFF in the zips, nodata as NaN.
    The first file's raster profile is left in profile_out["profile"], for writing."""
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".tif"):
                    continue
                with MemoryFile(zf.read(member)) as mem, mem.open() as src:
                    grid = src.read(1).astype("float64")
                    if src.nodata is not None:
                        grid[grid == src.nodata] = np.nan
                    profile_out.setdefault("profile", src.profile)
                yield _year_month(member), grid


def build_period(period: str, dest_root: Path = DATA_DIR) -> Path:
    """Download, average and write one period's 36 normals (float32, NaN for no data)
    to dest_root/<period>/, replacing any there; returns that folder. The decade
    archives are fetched every time, into a temporary folder that is then removed."""
    start, end = _parse_period(period)
    dest = dest_root / period
    dest.mkdir(parents=True, exist_ok=True)
    for variable in _VARIABLES:
        print(f"{variable}: averaging {period} ...")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            zips = []
            for decade in _decades(start, end):
                url = _decade_zip_url(variable, decade)
                path = Path(tmp) / url.rsplit("/", 1)[1]
                print(f"  downloading {url}")
                urllib.request.urlretrieve(url, path)  # noqa: S310 — fixed https host
                zips.append(path)
            holder: dict = {}
            means = _monthly_means(_read_members(zips, holder), start, end)
        if sorted(means) != list(range(1, 13)):
            raise RuntimeError(f"{variable}: expected 12 months, found {sorted(means)}")
        profile = {**holder["profile"], "dtype": "float32", "nodata": np.nan, "count": 1}
        for month, grid in means.items():
            out = dest / f"wc2.1_10m_{variable}_{month:02d}.tif"
            with rasterio.open(out, "w", **profile) as dst:
                dst.write(grid.astype("float32"), 1)
                dst.update_tags(source=SOURCE_TAG, period=period)
    print(f"Done: {dest}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--period", default="1981-2000", help="START-END, e.g. 2001-2020")
    build_period(parser.parse_args().period)
