"""Download CHIRPS v3 monthly rain over a region, for RESTREND (core/imagery/restrend.py).

CHIRPS v3 (Climate Hazards Center InfraRed Precipitation with Stations, version
3.0) estimates rain from satellite infrared, calibrated to station records, on
0.05° pixels from 60°S to 60°N, monthly from 1981. Cite it as Funk et al. (2026),
Scientific Data 13:718, doi:10.1038/s41597-026-07096-4, and its data repository,
doi:10.15780/G2JQ0P. Its monthly global files are cloud-optimized GeoTIFFs, so
only the region's window is read from each one. Where
CHIRPS has no value (the sea) its files hold negative numbers; they are written
as NaN.

Months are read one at a time, with a pause between them (--pause, in seconds).
The server limits how fast it is asked and publishes no figure: read two at a time
without a pause, it gave eight months in about eight seconds and then answered 429,
Too Many Requests (January 1, 2027). Each month read is kept in
data/chirps/months/{region}/, so a stopped run picks up where it stopped. Once
every month is in, they are written together to
data/chirps/chirps_monthly_{region}.tif: one band a month, named "YYYY-MM", in mm,
with the source, its citation and licence in the tags. The kept months then go.

The Climate Hazards Center says CHIRPS3 "is in the public domain" and "licensed
under a Creative Commons Attribution 4.0 International License" (its CHIRPS3 page,
read December 31, 2026). We cite it as CC BY asks.

The years default to Landsat's (1985-2023, scripts/ingest/download_landsat.py).

Usage:
    python scripts/ingest/download_chirps.py --region ethiopia [--start 1985] [--end 2023]
        [--pause 5]
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.windows import Window

from groundshift.core.imagery.chirps import DATA_DIR, SOURCE_TAG, chirps_path
from groundshift.core.imagery.scene_reader import _GDAL_ENV
from groundshift.regions.resolver import _REGISTRY

URL_TEMPLATE = (
    "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/cogs/"
    "chirps-v3.0.{year}.{month:02d}.cog"
)
# The global files' grid: 0.05° pixels from 180°W, 60°N.
ORIGIN = (-180.0, 60.0)
RESOLUTION = 0.05
_TOLERANCE = 1e-6  # the files give 0.05000000074505806 for 0.05
FIRST_YEAR, LAST_YEAR = 1985, 2023
PAUSE = 5.0  # seconds between reads: a Groundshift choice
CITATION = (
    "Funk C. et al. (2026), The Climate Hazards Center Infrared Precipitation with "
    "Stations, Version 3, Scientific Data 13:718, doi:10.1038/s41597-026-07096-4; "
    "Climate Hazards Center Infrared Precipitation with Stations version 3 (CHIRPS3) "
    "Data Repository, doi:10.15780/G2JQ0P (2025)"
)
LICENCE = (
    'The Climate Hazards Center: CHIRPS3 "is in the public domain" and "licensed under '
    'a Creative Commons Attribution 4.0 International License" (chc.ucsb.edu/data/chirps3)'
)


def window_for(bbox: list[float]) -> Window:
    """The box's window in the global files. Raises ValueError for a box whose
    edges are not on the 0.05° grid, or that reaches past 60° north or south."""
    west, south, east, north = bbox
    if north > 60 or south < -60:
        raise ValueError(f"CHIRPS covers 60°S to 60°N; the box {bbox} reaches beyond")
    edges = [(west - ORIGIN[0]) / RESOLUTION, (ORIGIN[1] - north) / RESOLUTION]
    edges += [(east - west) / RESOLUTION, (north - south) / RESOLUTION]
    if any(abs(e - round(e)) > _TOLERANCE for e in edges):
        raise ValueError(f"the box {bbox} does not lie on CHIRPS's 0.05° grid")
    col, row, width, height = (round(e) for e in edges)
    return Window(col, row, width, height)


def read_month(href: str, window: Window) -> np.ndarray:
    """One month's rain in the window, mm, NaN where CHIRPS has no value. Raises
    ValueError for a file not on the global grid."""
    import rasterio

    with rasterio.Env(**_GDAL_ENV), rasterio.open(href) as ds:
        t = ds.transform
        on_grid = (
            abs(t.c - ORIGIN[0]) < _TOLERANCE
            and abs(t.f - ORIGIN[1]) < _TOLERANCE
            and abs(t.a - RESOLUTION) < _TOLERANCE
            and abs(-t.e - RESOLUTION) < _TOLERANCE
        )
        if not on_grid:
            raise ValueError(f"{href} is not on CHIRPS's global grid: its transform is {t}")
        values = ds.read(1, window=window).astype("float32")
    values[values < 0] = np.nan
    return values


def download_chirps(
    region: str,
    bbox: list[float],
    start: int = FIRST_YEAR,
    end: int = LAST_YEAR,
    dest_root: Path = DATA_DIR,
    url_template: str = URL_TEMPLATE,
    pause: float = PAUSE,
) -> Path:
    """Read each month from start to end over bbox, pause seconds apart, and write
    the region's file.
    A file already there is kept as it is."""
    path = chirps_path(region, dest_root)
    if path.exists():
        return path
    window = window_for(bbox)
    kept = Path(dest_root) / "months" / region
    kept.mkdir(parents=True, exist_ok=True)
    months = [(y, m) for y in range(start, end + 1) for m in range(1, 13)]

    missing = [(y, m) for y, m in months if not (kept / f"{y}-{m:02d}.npy").exists()]
    for i, (year, month) in enumerate(missing):
        if i:
            time.sleep(pause)
        values = read_month(url_template.format(year=year, month=month), window)
        # Renamed once whole, so a save cut off is never taken for a month.
        part = kept / f"{year}-{month:02d}.part.npy"
        np.save(part, values)
        os.replace(part, kept / f"{year}-{month:02d}.npy")
    stack = np.stack([np.load(kept / f"{y}-{m:02d}.npy") for y, m in months])
    _write(path, stack, [f"{y}-{m:02d}" for y, m in months], bbox)
    shutil.rmtree(kept)
    return path


def _write(path: Path, stack: np.ndarray, names: list[str], bbox: list[float]) -> None:
    import rasterio
    from rasterio.transform import from_origin

    bands, rows, cols = stack.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=cols,
        height=rows,
        count=bands,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(bbox[0], bbox[3], RESOLUTION, RESOLUTION),
        compress="deflate",
        predictor=3,
        nodata=np.nan,
    ) as ds:
        ds.write(stack.astype("float32"))
        ds.descriptions = tuple(names)
        ds.update_tags(
            source=SOURCE_TAG,
            citation=CITATION,
            licence=LICENCE,
            url=URL_TEMPLATE,
            units="mm per month",
            nodata="NaN: no CHIRPS value (the sea)",
            read=date.today().isoformat(),
        )


def main(argv: list[str] | None = None) -> None:
    from rasterio.errors import RasterioIOError

    parser = argparse.ArgumentParser(description="Download CHIRPS v3 monthly rain.")
    parser.add_argument("--region", default="ethiopia", choices=list(_REGISTRY))
    parser.add_argument("--start", type=int, default=FIRST_YEAR)
    parser.add_argument("--end", type=int, default=LAST_YEAR)
    parser.add_argument("--pause", type=float, default=PAUSE, help="seconds between reads")
    args = parser.parse_args(argv)
    box = _REGISTRY[args.region]
    bbox = [box.min_lon, box.min_lat, box.max_lon, box.max_lat]
    try:
        path = download_chirps(args.region, bbox, args.start, args.end, pause=args.pause)
    except RasterioIOError as exc:
        cause = f" ({exc.__cause__})" if exc.__cause__ else ""
        raise SystemExit(
            f"Stopped: {exc}{cause}. The months read so far are kept. Wait a while and run it "
            "again to go on from there; a longer --pause asks the server less often."
        )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
