"""Satellite scenes read onto a region's 0.1 degree cells, with clouds left out.

A scene's cell value is the mean reflectance of its clear pixels in the cell.
Reading every pixel is out of reach: a year of Sentinel-2 over Ethiopia is 15,077
scenes of 120 million pixels a band. Cloud-optimised GeoTIFFs carry overviews
(the same image at 2, 4, 8 ... times coarser), and each layer is read at a named
overview instead. Each pixel's quality flag (Sentinel-2's scene classification,
Landsat's QA_PIXEL) is read at the overview of the same pixel size, and pixels
not flagged clear are left out before the average.

The two are made differently, and that limits the mask. A quality overview is a
sample (one pixel's flag), and a reflectance overview mixes the pixels around it
(Landsat's are their mean; Sentinel-2's a smoothing kernel), so a cloud's edge can
leak into pixels flagged clear beside it. Product.grow leaves out that many
pixels around each flagged one. The downloads' settings come from a measurement
against full-resolution masking, cited where they are set.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject

# Degrees a side of the NDVI grid: a Groundshift choice, finer than the 10' climate
# grid the NDVI is averaged onto.
RESOLUTION = 0.1
_DECIMALS = 6

# rasterio 1.5.0's reproject from arrays warned "Dataset has no geotransform" once
# in about 700 threaded calls (177 Sentinel-2 scenes over Lake Tana, four passes,
# December 2026), never one at a time. Threaded and serial results were the same
# in the passes compared, but an array without its georeferencing would put a
# scene's cells nowhere, so scenes are read in threads and warped one at a time:
# a warp onto the cells takes milliseconds, a read most of a second.
_WARP_LOCK = threading.Lock()

# GDAL's words for a file the server says is not there (its curl reader writes
# "HTTP response code: %d"), and for one it holds that is not a GeoTIFF: scenes
# the catalog lists whose file the store does not hold readable. Planetary Computer
# answered 404 for LC09_L2SP_171058_20221121's files and held an HTML page of
# 14,407 bytes as LC08_L2SP_168052_20221108's QA_PIXEL.TIF (December 2026).
_NOT_FOUND = re.compile(r"HTTP response code: 404\b")
_NOT_A_GEOTIFF = re.compile(r"not recognized as being in a supported file format")

# Remote reads: no directory listing per file, and GDAL retries a busy server. A
# file's header (one directory per overview) is fetched in one 64 KB request, not
# piece by piece, and requests share HTTP/2 connections: Landsat from Planetary
# Computer went from 2.0 to 9.6 scenes a second at 16 threads (7.7 with the first
# alone), Sentinel-2 from Earth Search from 8.8 to 9.6, with the same values
# (December 2026). GDAL waits on a stalled connection for ever unless given a
# timeout: one read held a year of Sentinel-2 for an hour and a half after the run
# had failed. A scene's files take a second or two; a request that takes 60 s (or
# 15 s to connect) raises an OSError, which read_scenes tries again.
_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_USERAGENT": "groundshift-ingest",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_INGESTED_BYTES_AT_OPEN": "65536",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_CONNECTTIMEOUT": "15",
}


@dataclass(frozen=True)
class Product:
    """How to read one product's scenes.

    bands maps the names the caller uses to the item's asset keys; quality is the
    quality layer's asset key, and clear turns its values into True where a pixel
    is clear. band_overview and quality_overview are the overview factors read
    (1 is full resolution): the quality layer's must give it the bands' pixels.
    Reflectance is value * scale + offset; values outside valid (inclusive, in the
    file's numbers) are left out. grow leaves out that many pixels around each
    pixel not flagged clear.
    """

    bands: Mapping[str, str]
    quality: str
    band_overview: int
    quality_overview: int
    scale: float
    offset: float
    clear: Callable[[np.ndarray], np.ndarray]
    valid: tuple[float, float] | None = None
    grow: int = 0


def region_grid(bbox: list[float]) -> tuple[Affine, tuple[int, int]]:
    """The region's 0.1 degree grid: its transform from the north-west corner, and
    its shape (rows north to south, columns west to east)."""
    west, south, east, north = bbox
    shape = (round((north - south) / RESOLUTION), round((east - west) / RESOLUTION))
    return Affine(RESOLUTION, 0.0, west, 0.0, -RESOLUTION, north), shape


def cell_centres(bbox: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """The region's cell centres (y north to south, x west to east), rounded to
    six decimals so the same cell has the same label whatever the arithmetic."""
    transform, (rows, cols) = region_grid(bbox)
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    return np.round(y, _DECIMALS), np.round(x, _DECIMALS)


def read_scene(
    hrefs: Mapping[str, str], product: Product, transform: Affine, shape: tuple[int, int]
) -> dict[str, np.ndarray]:
    """Each band's mean clear reflectance per cell of the grid, NaN where the scene
    has no clear pixel. hrefs maps the item's asset keys to readable links."""
    with rasterio.Env(**_GDAL_ENV):
        flags, _, _, _ = _read(hrefs[product.quality], product.quality_overview)
        keep = np.asarray(product.clear(flags), dtype=bool)
        if product.grow:
            keep = ~_grow(~keep, product.grow)
        out = {}
        for name, asset in product.bands.items():
            values, src_transform, crs, nodata = _read(hrefs[asset], product.band_overview)
            if values.shape != keep.shape:
                raise ValueError(
                    f"The quality layer {product.quality} at x{product.quality_overview} is "
                    f"{keep.shape} pixels, and {asset} at x{product.band_overview} is "
                    f"{values.shape}: the quality layer must be read on the bands' pixels."
                )
            source = values.astype("float32")
            valid = keep if nodata is None else keep & (values != nodata)
            if product.valid is not None:
                valid &= (values >= product.valid[0]) & (values <= product.valid[1])
            source[~valid] = np.nan
            cells = np.full(shape, np.nan, dtype="float32")
            with _WARP_LOCK:
                reproject(
                    source,
                    cells,
                    src_transform=src_transform,
                    src_crs=crs,
                    src_nodata=np.nan,
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.average,
                )
            out[name] = cells * product.scale + product.offset
    return out


def https_only(
    scenes: Sequence[tuple[str, Mapping[str, str]]],
) -> tuple[list[tuple[str, Mapping[str, str]]], list[str]]:
    """The (id, {asset key: link}) scenes whose links are all https, and the ids of
    those set aside. Earth Search links a few re-catalogued Sentinel-2 scenes to
    the requester-pays JP2 bucket (s3://sentinel-s2-l2a), which anonymous reads
    cannot open (1 of 681 scenes over Ethiopia, November 15-30, 2023)."""
    readable, set_aside = [], []
    for scene_id, hrefs in scenes:
        if all(href.startswith("https://") for href in hrefs.values()):
            readable.append((scene_id, hrefs))
        else:
            set_aside.append(scene_id)
    return readable, set_aside


def describe_set_aside(scene_ids: Sequence[str], listed: int = 20) -> str:
    """A file tag naming the scenes https_only set aside (the first listed of them)."""
    return _describe(scene_ids, "whose links were not https", listed)


def describe_missing(scene_ids: Sequence[str], listed: int = 20) -> str:
    """A file tag naming the scenes read_scenes found missing (the first listed)."""
    return _describe(
        scene_ids,
        "the catalog lists whose file the store does not hold readable (404 Not Found, "
        "or a file that is not a GeoTIFF)",
        listed,
    )


def _describe(scene_ids: Sequence[str], what: str, listed: int) -> str:
    count = len(scene_ids)
    text = f"{count} scene{'' if count == 1 else 's'} {what}"
    if count:
        names = ", ".join(scene_ids[:listed])
        more = f" and {count - listed} more" if count > listed else ""
        text += f": {names}{more}"
    return text


def read_scenes(
    scenes: Sequence[tuple[str, Mapping[str, str]]],
    product: Product,
    transform: Affine,
    shape: tuple[int, int],
    *,
    sign: Callable[[str], str] = lambda href: href,
    workers: int = 8,
    attempts: int = 3,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, list[str]]:
    """Read (id, {asset key: link}) scenes onto the grid, workers at a time.

    Returns the flat cell index of every scene's cell where all bands have a value,
    the bands' values there, the position in scenes of the scene each came from,
    and the ids of scenes the store does not hold readable. Links pass through sign
    as they are read (a token may expire during a long run). A scene whose file the
    server answers 404 Not Found for is listed by the catalog but not held by the
    store: trying again cannot help, so it is set aside at once and returned for
    the caller to name. A file that is not a GeoTIFF is tried again (a damaged
    transfer could look the same), then set aside likewise. Any other read that
    fails on the network is tried again, attempts times in all; then the run stops
    naming the scene, rather than leave it out unsaid. A ValueError (a wrong
    setting) is not tried again.
    """

    def one(position):
        scene_id, hrefs = scenes[position]
        for attempt in range(1, attempts + 1):
            try:
                signed = {key: sign(href) for key, href in hrefs.items()}
                bands = read_scene(signed, product, transform, shape)
                break
            except OSError as exc:
                if _NOT_FOUND.search(str(exc)):
                    return None
                if attempt == attempts and _NOT_A_GEOTIFF.search(str(exc)):
                    return None
                if attempt == attempts:
                    raise RuntimeError(
                        f"Scene {scene_id} could not be read in {attempts} attempts: {exc}"
                    ) from exc
        seen = np.logical_and.reduce([np.isfinite(v) for v in bands.values()])
        cells = np.flatnonzero(seen)
        values = {name: np.asarray(v).ravel()[cells] for name, v in bands.items()}
        return cells, values, np.full(cells.size, position, dtype=np.int32)

    cells, values, origin, missing = [], {name: [] for name in product.bands}, [], []
    started, step = time.monotonic(), max(1, len(scenes) // 20)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, position) for position in range(len(scenes))]
        positions = {future: position for position, future in enumerate(futures)}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                if result is None:
                    missing.append(scenes[positions[future]][0])
                else:
                    scene_cells, scene_values, scene_origin = result
                    cells.append(scene_cells)
                    origin.append(scene_origin)
                    for name in values:
                        values[name].append(scene_values[name])
                if done % step == 0 or done == len(scenes):
                    print(f"    {done}/{len(scenes)} scenes ({time.monotonic() - started:.0f} s)")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    missing.sort()
    if not cells:
        empty = np.empty(0, dtype=np.int32)
        return empty, {name: np.empty(0) for name in values}, empty, missing
    return (
        np.concatenate(cells),
        {name: np.concatenate(v) for name, v in values.items()},
        np.concatenate(origin),
        missing,
    )


def median_by_cell(cells: np.ndarray, values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Each cell's median of the values recorded for it (cells are flat indices into
    shape); NaN for a cell with none."""
    grid = np.full(shape[0] * shape[1], np.nan)
    medians = pd.Series(values).groupby(cells).median()
    grid[medians.index.to_numpy()] = medians.to_numpy()
    return grid.reshape(shape)


def _read(href: str, factor: int):
    """The layer's first band at overview factor (1: full resolution), with the
    overview's transform, the CRS and the nodata value."""
    with rasterio.open(href) as ds:
        if factor == 1:
            return ds.read(1), ds.transform, ds.crs, ds.nodata
        overviews = ds.overviews(1)
        if factor not in overviews:
            raise ValueError(f"{href} has no x{factor} overview; it has {overviews}.")
        level = overviews.index(factor)
    with rasterio.open(href, OVERVIEW_LEVEL=level) as ov:
        return ov.read(1), ov.transform, ov.crs, ov.nodata


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    """mask with each True spread to the pixels within pixels of it (a square)."""
    padded = np.pad(mask, pixels)
    out = np.zeros_like(mask)
    rows, cols = mask.shape
    for di in range(2 * pixels + 1):
        for dj in range(2 * pixels + 1):
            out |= padded[di : di + rows, dj : dj + cols]
    return out
