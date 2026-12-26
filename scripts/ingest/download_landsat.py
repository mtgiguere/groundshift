"""Download Landsat Collection 2 NDVI trend surface for use with LandsatSource.

Queries Microsoft Planetary Computer's STAC catalog (free, no account) for USGS
Landsat Collection 2 Level-2 scenes over a named region, under a cloud-cover limit
(30% by default), one year at a time from 1985 to --end-year (2023 by default).
Each scene's red and near-infrared bands are read onto 0.1 degree cells, each
cell the mean reflectance of its clear pixels: those whose QA_PIXEL flags no fill,
cloud, cloud dilation, cirrus, cloud shadow or snow
(groundshift/core/imagery/scene_reader.py). Each year's scenes are kept, cell by
cell with their sensor, in data/landsat/years/: a stopped run picks up where it
stopped, and the sensors can be compared without reading them again. TM, ETM+
and OLI read NDVI differently, so each scene's NDVI is put on the newest sensor's
scale first (--harmonize: by default by lines fitted on the region's own overlap;
groundshift/core/imagery/landsat_sensors.py). A year's NDVI is each cell's median
of its scenes' NDVI. An OLS line is fitted per cell
over the years it was seen, and the slope is saved as a GeoTIFF to
data/landsat/landsat_ndvi_trend_{region}.tif, with how it was made in its tags.
Each year's NDVI is saved beside it, under each sensor correction the region
allows, in landsat_ndvi_years_{region}.tif (bands named "{correction} {year}"),
for zone confidence's trend rules (groundshift/core/opportunity/trend_rules.py).

Planetary Computer's files refuse unsigned reads. Its token endpoint is
anonymous, and a token lasts about an hour, so one is fetched again before it
runs out. Earth Search lists the same scenes but links them to the USGS
requester-pays bucket, which refuses anonymous reads (checked December 2026).

The slope value (NDVI/year) is the primary output: negative = multi-decade
decline, positive = long-term improvement.

Usage:
    python scripts/ingest/download_landsat.py [--region ethiopia]

Install the optional ingest dependencies first:
    pip install groundshift[ingest]
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (gives xarray the .rio GeoTIFF writer)
import xarray as xr

from groundshift.core.imagery import scene_reader
from groundshift.core.imagery.landsat_sensors import (
    SENSOR,
    Harmonization,
    as_delivered,
    fit_region,
    record_ndvi,
    record_sensors,
    roy_2016,
)
from groundshift.core.imagery.scene_reader import (
    Product,
    cell_centres,
    median_by_cell,
    region_grid,
)
from groundshift.core.imagery.trend import ols_slope

DATA_DIR = Path(__file__).parents[2] / "data" / "landsat"

# Microsoft Planetary Computer: USGS Landsat Collection 2 Level-2, over https.
_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
_COLLECTION = "landsat-c2-l2"
_TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{_COLLECTION}"
_TOKEN_MARGIN_SECONDS = 300  # fetch a new token this long before the old one expires

# Region bounding boxes [west, south, east, north] for STAC bbox query.
_REGION_BBOX: dict[str, list[float]] = {
    "ethiopia": [33.0, 3.0, 48.0, 15.0],
    "colombia": [-79.0, -4.0, -67.0, 13.0],
    "central_america": [-92.0, 7.0, -77.0, 18.0],
}

# Full archive start — Landsat 5 TM operational from 1984.
_FIRST_YEAR = 1985

# QA_PIXEL bits 0-5 (USGS, Landsat 8-9 C2 L2 Science Product Guide LSDS-1619 v6.0,
# Table 6-2; Landsat 4-7, LSDS-1618 v4.0, Table 5-5): fill, dilated cloud, cirrus
# (8-9 only), cloud, cloud shadow, snow. USGS's own clear bit (6) is unset over
# water, which counts as clear here, as it does for Sentinel-2.
_FLAG_BITS = 0b111111


def _qa_clear(qa: np.ndarray) -> np.ndarray:
    """True where QA_PIXEL flags no fill, cloud, dilation, cirrus, shadow or snow."""
    return (qa.astype("uint16") & _FLAG_BITS) == 0


# Surface reflectance is DN * 0.0000275 - 0.2, valid for DN 7273-43636 (reflectance
# 0 to 1), the same for TM, ETM+ and OLI (LSDS-1619 Table 6-1, LSDS-1618 Table 5-1).
#
# Overviews x16 put bands and QA on 480 m pixels. Against full-resolution masking
# (scripts/check_imagery_mask.py; a 2023 Landsat 8, 2015 Landsat 7 and 2000
# Landsat 5 scene over Ethiopia, 20-27% cloud) a scene's cell NDVI differed by
# 0.002-0.009 typically and 0.03-0.05 at the 95th percentile; at x32, 0.003-0.025
# and 0.05-0.15; unmasked, cloudy cells differed by 0.21-0.42. Leaving out the
# pixels beside clouds lowered the worst cells but raised the typical difference
# and lost 30-44 cells a scene.
_PRODUCT = Product(
    bands={"red": "red", "nir": "nir08"},
    quality="qa_pixel",
    band_overview=16,
    quality_overview=16,
    scale=2.75e-05,
    offset=-0.2,
    clear=_qa_clear,
    valid=(7273, 43636),
)
_METHOD = (
    "bands and QA_PIXEL at overview x16 (480 m pixels); clear: QA_PIXEL bits 0-5 "
    "unset; reflectance DN * 0.0000275 - 0.2 for DN 7273-43636; a scene's cell value "
    "the mean of its clear pixels; a year's NDVI the median of its scenes' NDVI; "
    "scenes with a link other than https set aside"
)


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _expected_filename(region: str) -> str:
    return f"landsat_ndvi_trend_{region}.tif"


def _years_filename(region: str) -> str:
    return f"landsat_ndvi_years_{region}.tif"


def _year_path(dest_dir: Path, region: str, year: int) -> Path:
    return dest_dir / "years" / f"landsat_scenes_{region}_{year}.npz"


def _all_files_present(dest_dir: Path, region: str) -> bool:
    return all((dest_dir / name(region)).exists() for name in (_expected_filename, _years_filename))


def _compute_ndvi(red, nir):
    """Compute NDVI = (NIR − Red) / (NIR + Red). Result ∈ [−1, 1]."""
    return (nir - red) / (nir + red)


def _refuse_impossible_ndvi(ndvi: np.ndarray, what: str) -> None:
    """NDVI lies in [-1, 1] when both reflectances are positive: beyond it, the
    numbers were not turned into reflectance correctly."""
    beyond = np.isfinite(ndvi) & (np.abs(ndvi) > 1)
    if beyond.any():
        raise ValueError(
            f"{what}: NDVI beyond -1..1 in {int(beyond.sum())} cells (as far as "
            f"{float(np.nanmax(np.abs(ndvi))):.2f}): the scale or offset that turns the "
            "scenes' numbers into reflectance is wrong. Nothing was written."
        )


# ---------------------------------------------------------------------------
# I/O boundary
# ---------------------------------------------------------------------------


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another https address (download_land_tenure.py has
    the same guard: ingest scripts run as files, so they share no module)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise OSError(f"Refusing a redirect off https: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "groundshift-ingest"})
    return urllib.request.build_opener(_HttpsOnlyRedirect).open(request, timeout=60)


def _fetch_token() -> tuple[str, float]:
    """Planetary Computer's anonymous read token for the collection's files, and
    when it expires (seconds since the epoch)."""
    with _open(_TOKEN_URL) as response:
        if not response.geturl().startswith("https://"):
            raise OSError(f"Token request ended off https: {response.geturl()}")
        body = json.loads(response.read())
    expiry = datetime.fromisoformat(body["msft:expiry"].replace("Z", "+00:00"))
    return body["token"], expiry.timestamp()


class _Signer:
    """Signs links with a token, fetching one when there is none or the one held
    expires within the margin. Scenes are read in threads, so one fetch at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expiry = 0.0

    def __call__(self, href: str) -> str:
        with self._lock:
            if self._token is None or time.time() > self._expiry - _TOKEN_MARGIN_SECONDS:
                self._token, self._expiry = _fetch_token()
            token = self._token
        return f"{href.split('?')[0]}?{token}"


def _settings(max_cloud_cover: float) -> str:
    return f"{_STAC_URL} {_COLLECTION}; cloud cover < {max_cloud_cover}%; {_METHOD}"


def _kept_year(path: Path, settings: str) -> dict[str, np.ndarray] | None:
    """The year's scenes kept by an earlier run under the same settings, else None."""
    if not path.exists():
        return None
    with np.load(path) as kept:
        if str(kept["settings"]) != settings:
            return None
        return {key: kept[key] for key in kept.files}


def _read_year(catalog, signer, bbox, year, max_cloud_cover, workers):
    """The year's scenes on the region's cells: each record's flat cell index, red,
    nir and scene (a position in scene_ids and platforms). None with no scene."""
    search = catalog.search(
        collections=[_COLLECTION],
        bbox=bbox,
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    items = list(search.items())
    if not items:
        return None
    assets = ("red", "nir08", "qa_pixel")
    scenes, set_aside = scene_reader.https_only(
        [(i.id, {key: i.assets[key].href for key in assets}) for i in items]
    )
    items = [i for i in items if i.id not in set(set_aside)]
    transform, shape = region_grid(bbox)
    cells, values, scene, missing = scene_reader.read_scenes(
        scenes, _PRODUCT, transform, shape, sign=signer, workers=workers
    )
    if missing:
        # The records' scene positions count the scenes read, so a missing scene
        # leaves scene_ids and platforms, and the positions after it close up.
        read = [n for n, (scene_id, _) in enumerate(scenes) if scene_id not in set(missing)]
        position = np.full(len(scenes), -1, dtype=np.int32)
        position[read] = np.arange(len(read), dtype=np.int32)
        scene = position[scene]
        items = [items[n] for n in read]
    return {
        "cells": cells.astype(np.int32),
        "red": values["red"].astype(np.float32),
        "nir": values["nir"].astype(np.float32),
        "scene": scene,
        "scene_ids": np.array([i.id for i in items]),
        "platforms": np.array([i.properties["platform"] for i in items]),
        "set_aside": np.array(set_aside, dtype=str),
        "missing": np.array(missing, dtype=str),
    }


HARMONIZE = ("region", "roy2016", "none")
# Fewest cell-months two sensors must share for a region to fit its own line: a
# Groundshift choice, no source sets it. Ethiopia had 66,901 (TM and ETM+) and
# 256,727 (ETM+ and OLI, 2013-2016); 1,000 stops only a fit on a handful of months.
_MIN_PAIRS = 1000


def _harmonization(choice: str, paths: list[Path], min_pairs: int) -> Harmonization:
    """How the run's sensors are put on one scale, from the kept years at paths."""
    present = set()
    for path in paths:
        with np.load(path) as kept:
            present |= {SENSOR.get(p, p) for p in kept["platforms"].tolist()}
    if choice == "none":
        return as_delivered()
    if choice == "roy2016":
        return roy_2016(present)
    if choice != "region":
        raise ValueError(f"--harmonize is one of {', '.join(HARMONIZE)}, not {choice!r}")

    def kept_years():
        for path in paths:
            with np.load(path) as kept:
                yield {key: kept[key] for key in kept.files}

    return fit_region(kept_years(), present, min_pairs=min_pairs)


def _year_ndvi(
    records: dict[str, np.ndarray],
    bbox: list[float],
    year: int,
    harmonization: Harmonization | None = None,
) -> xr.DataArray:
    """The year's NDVI on the region's cells: each cell's median of its scenes' NDVI,
    each scene's first put on one scale by harmonization (as delivered without)."""
    _, shape = region_grid(bbox)
    ndvi = record_ndvi(records)
    if harmonization is not None:
        ndvi = harmonization.apply(ndvi, record_sensors(records))
    ndvi = median_by_cell(records["cells"], ndvi, shape)
    _refuse_impossible_ndvi(ndvi, str(year))
    y, x = cell_centres(bbox)
    return xr.DataArray(ndvi.astype("float32"), dims=("y", "x"), coords={"y": y, "x": x})


def download_landsat(
    region: str = "ethiopia",
    dest_dir: Path = DATA_DIR,
    end_year: int = 2023,
    max_cloud_cover: float = 30.0,
    workers: int = 16,
    harmonize: str = "region",
    min_pairs: int = _MIN_PAIRS,
) -> None:
    """Download Landsat NDVI trend surface for the named region.

    Skips download if landsat_ndvi_trend_{region}.tif and landsat_ndvi_years_{region}.tif
    already exist. A year kept
    in data/landsat/years/ under the same settings is not read again. harmonize
    puts the sensors on one scale: "region" fits lines on the region's own overlap
    (at least min_pairs cell-months a pair of sensors), "roy2016" uses Roy et al.
    (2016), "none" leaves them as delivered.
    Requires pystac-client: pip install groundshift[ingest]
    Raises RuntimeError when no year has a scene, and ValueError, once the years are
    kept, when the region has too few cell-months to fit its own line.
    """
    try:
        import pystac_client
    except ImportError as exc:
        raise ImportError(
            "pystac-client is required for Landsat download. "
            "Install it with: pip install groundshift[ingest]"
        ) from exc

    if _all_files_present(dest_dir, region):
        print(f"Landsat trend data already present at {dest_dir} — skipping download.")
        return

    if region not in _REGION_BBOX:
        raise ValueError(f"Unknown region '{region}'. Available: {sorted(_REGION_BBOX)}")

    bbox = _REGION_BBOX[region]
    settings = _settings(max_cloud_cover)
    print(f"Querying Landsat C2 L2 scenes for {region}, {_FIRST_YEAR}-{end_year}...")
    catalog = pystac_client.Client.open(_STAC_URL)
    signer = _Signer()
    kept_years, total, set_aside, missing = [], 0, [], []
    for year in range(_FIRST_YEAR, end_year + 1):
        path = _year_path(dest_dir, region, year)
        records = _kept_year(path, settings)
        if records is not None:
            print(f"  {year}: kept from an earlier run ({records['scene_ids'].size} scenes)")
        else:
            records = _read_year(catalog, signer, bbox, year, max_cloud_cover, workers)
            if records is None:
                print(f"  {year}: no scenes")
                continue
            aside, lost = records["set_aside"].size, records["missing"].size
            note = f" ({aside} set aside: links not https)" if aside else ""
            note += f" ({lost} not held readable by the store: left out)" if lost else ""
            print(f"  {year}: {records['scene_ids'].size} scenes{note}")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, settings=np.array(settings), year=np.array(year), **records)
        set_aside += records["set_aside"].tolist()
        # Years kept before December 25, 2026 have no "missing": a missing file
        # stopped those runs, so none of them lacks a scene.
        missing += records["missing"].tolist() if "missing" in records else []
        if not records["scene_ids"].size:
            continue
        total += records["scene_ids"].size
        kept_years.append((year, path))
    if not kept_years:
        raise RuntimeError(
            f"No Landsat scenes found for {region} ({_FIRST_YEAR}-{end_year}) "
            f"with cloud cover < {max_cloud_cover}%. Try a higher cloud cover threshold."
        )

    paths = [path for _, path in kept_years]
    harmonization = _harmonization(harmonize, paths, min_pairs)
    print(f"  Sensors {harmonization.method}")
    # Each year under every sensor correction, for the zone trend rules: the size
    # rule's floor is how far the corrections alone move a zone's trend.
    corrections, methods = {}, {}
    for choice in HARMONIZE:
        try:
            corrections[choice] = (
                harmonization if choice == harmonize else _harmonization(choice, paths, min_pairs)
            )
            methods[choice] = corrections[choice].method
        except ValueError as exc:
            methods[choice] = f"not fitted: {exc}"
    years = {choice: [] for choice in corrections}
    for year, path in kept_years:
        with np.load(path) as kept:
            records = {key: kept[key] for key in kept.files}
        for choice, correction in corrections.items():
            ndvi = _year_ndvi(records, bbox, year, correction)
            years[choice].append(ndvi.expand_dims(time=[year]))
    # Every year is read onto the same cells; join="exact" refuses any that differ.
    stacks = {c: xr.concat(ndvi, dim="time", join="exact") for c, ndvi in years.items()}

    print("  Fitting per-cell OLS trend...")
    slope = ols_slope(stacks[harmonize]).transpose("y", "x")
    tags = {
        "catalog": f"{_STAC_URL} {_COLLECTION}",
        "years": f"{_FIRST_YEAR}-{end_year}",
        "years_with_scenes": str(len(kept_years)),
        "max_cloud_cover": str(max_cloud_cover),
        "scenes": str(total),
        "set_aside": scene_reader.describe_set_aside(set_aside),
        "missing": scene_reader.describe_missing(missing),
        "clear": "QA_PIXEL bits 0-5 unset (no fill, dilated cloud, cirrus, cloud, "
        "cloud shadow or snow)",
        "composite": "OLS slope of each cell's yearly NDVI (NDVI per year) over the years "
        f"it was seen; {_METHOD}",
        "harmonize": harmonize,
        "sensors": harmonization.method,
        "made_by": f"scripts/ingest/download_landsat.py on {date.today().isoformat()}",
        # USGS asks for "a statement of the data source" (USGS FAQ, "Are there any
        # restrictions on the use or redistribution of Landsat data?").
        "attribution": "Landsat Collection 2 Level-2 data from the U.S. Geological Survey, "
        "read from Microsoft Planetary Computer",
    }
    out_path = dest_dir / _expected_filename(region)
    slope.astype("float32").rio.write_crs("EPSG:4326").rio.to_raster(out_path, tags=tags)
    print(f"  -> {out_path}")
    years_path = dest_dir / _years_filename(region)
    _write_years(years_path, stacks, tags, methods)
    print(f"  -> {years_path}")
    print("Landsat download complete.")


def _write_years(
    path: Path,
    stacks: dict[str, xr.DataArray],
    tags: dict[str, str],
    methods: dict[str, str],
) -> None:
    """Each year's NDVI on the region's cells, one band a correction and year, named
    "{correction} {year}" (in HARMONIZE's order), with the trend file's provenance
    and each correction's lines or why it was not fitted."""
    import rasterio

    bands = xr.concat(list(stacks.values()), dim="time").rename(time="band")
    names = [f"{c} {int(y)}" for c, stack in stacks.items() for y in stack.time.values]
    bands = bands.assign_coords(band=np.arange(1, len(names) + 1)).transpose("band", "y", "x")
    year_tags = {
        **{k: v for k, v in tags.items() if k not in ("composite", "sensors")},
        "composite": "each cell's NDVI of each year, the median of its scenes' NDVI, under "
        f"each sensor correction (band names: correction and year); {_METHOD}",
        "corrections": ", ".join(stacks),
        **{f"sensors_{choice}": method for choice, method in methods.items()},
    }
    bands.astype("float32").rio.write_crs("EPSG:4326").rio.to_raster(path, tags=year_tags)
    with rasterio.open(path, "r+") as ds:
        ds.descriptions = tuple(names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Landsat NDVI trend surface.")
    parser.add_argument("--region", default="ethiopia", choices=list(_REGION_BBOX))
    parser.add_argument("--end-year", type=int, default=2023)
    parser.add_argument("--max-cloud-cover", type=float, default=30.0)
    # Reads wait on the network, not the processor: 16 at once read Sentinel-2
    # at 8.8 scenes a second, 8 at 5.4 (December 2026).
    parser.add_argument("--workers", type=int, default=16, help="scenes read at once")
    parser.add_argument(
        "--harmonize",
        default="region",
        choices=HARMONIZE,
        help="put TM, ETM+ and OLI on one scale: region (lines fitted on the region's own "
        "overlap, the default), roy2016 (Roy et al. 2016) or none",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=_MIN_PAIRS,
        help=f"cell-months two sensors must share to fit the region's line ({_MIN_PAIRS})",
    )
    args = parser.parse_args()
    try:
        download_landsat(
            region=args.region,
            end_year=args.end_year,
            max_cloud_cover=args.max_cloud_cover,
            workers=args.workers,
            harmonize=args.harmonize,
            min_pairs=args.min_pairs,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
