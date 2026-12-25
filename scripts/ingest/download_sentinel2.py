"""Download Sentinel-2 NDVI composite for use with Sentinel2Source.

Queries the AWS Element 84 Earth Search STAC catalog (free, no account required)
for Sentinel-2 L2A scenes of one year over a named region, under a cloud-cover
limit (20% by default). Each scene's red and near-infrared bands (Sentinel-2's B04
and B08, which Earth Search names red and nir) are read onto 0.1 degree cells,
each cell the mean reflectance of its clear pixels: those ESA's scene
classification calls vegetation, not vegetated or water
(groundshift/core/imagery/scene_reader.py). NDVI is computed from each cell's
median red and median nir over the year, and saved as a GeoTIFF to
data/sentinel2/sentinel2_ndvi_{region}.tif, with how it was made in its tags. A
region's file stands until it is deleted, whatever --year asks for.

Usage:
    python scripts/ingest/download_sentinel2.py [--region ethiopia] [--year 2023]

Install the optional ingest dependencies first:
    pip install groundshift[ingest]
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (gives xarray the .rio GeoTIFF writer)
import xarray as xr

from groundshift.core.imagery import scene_reader
from groundshift.core.imagery.scene_reader import (
    Product,
    cell_centres,
    median_by_cell,
    region_grid,
)

DATA_DIR = Path(__file__).parents[2] / "data" / "sentinel2"

# AWS Element 84 Earth Search STAC API — free, no authentication required.
_STAC_URL = "https://earth-search.aws.element84.com/v1"
_COLLECTION = "sentinel-2-l2a"

# Region bounding boxes [west, south, east, north] for STAC bbox query.
_REGION_BBOX: dict[str, list[float]] = {
    "ethiopia": [33.0, 3.0, 48.0, 15.0],
    "colombia": [-79.0, -4.0, -67.0, 13.0],
    "central_america": [-92.0, 7.0, -77.0, 18.0],
}

# ESA's scene classification (SentiWiki, "S2 Processing", Table 3): 0 no data,
# 1 saturated or defective, 2 cast shadows, 3 cloud shadows, 4 vegetation, 5 not
# vegetated, 6 water, 7 unclassified, 8 cloud medium probability, 9 cloud high
# probability, 10 thin cirrus, 11 snow or ice.
_CLEAR_CLASSES = (4, 5, 6)


def _scl_clear(scl: np.ndarray) -> np.ndarray:
    """True where the scene class is vegetation, not vegetated or water."""
    return np.isin(scl, _CLEAR_CLASSES)


# Earth Search's items give raster:bands offset -0.1, ESA's BOA_ADD_OFFSET of -1000
# from processing baseline 04.00 (January 2022), but Earth Search has applied it to
# the pixels already: a 2019 scene of tile 37NCJ (no offset) and 2021 and 2023
# scenes (offset given) have the same values, vegetation's red DN medians 842, 893
# and 689 (checked December 2026; also github.com/sertit/eoreader/discussions/120).
# Applied again it made cells' NDVI 1.39. Reflectance is DN / 10000.
#
# Overviews x16 for the 10 m bands and x8 for the 20 m scene classes put both on
# 160 m pixels. Against full-resolution masking (scripts/check_imagery_mask.py,
# three 2023 scenes over Ethiopia, 8-15% cloud) a scene's cell NDVI differed by
# 0.001-0.002 typically and 0.009-0.014 at the 95th percentile; unmasked, cloudy
# cells differed by 0.11-0.25. Leaving out the pixels beside clouds did not help.
_PRODUCT = Product(
    bands={"red": "red", "nir": "nir"},
    quality="scl",
    band_overview=16,
    quality_overview=8,
    scale=1e-4,
    offset=0.0,
    clear=_scl_clear,
)


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _ndvi_from_bands(b4: xr.DataArray, b8: xr.DataArray) -> xr.DataArray:
    """Compute NDVI = (NIR − Red) / (NIR + Red). Result ∈ [−1, 1]."""
    return (b8 - b4) / (b8 + b4)


def _expected_filename(region: str) -> str:
    """The file Sentinel2Source reads for the region."""
    return f"sentinel2_ndvi_{region}.tif"


def _all_files_present(dest_dir: Path, region: str) -> bool:
    return (dest_dir / _expected_filename(region)).exists()


def _refuse_impossible_ndvi(ndvi: np.ndarray) -> None:
    """NDVI lies in [-1, 1] when both reflectances are positive: beyond it, the
    numbers were not turned into reflectance correctly."""
    beyond = np.isfinite(ndvi) & (np.abs(ndvi) > 1)
    if beyond.any():
        raise ValueError(
            f"NDVI beyond -1..1 in {int(beyond.sum())} cells (as far as "
            f"{float(np.nanmax(np.abs(ndvi))):.2f}): the scale or offset that turns the "
            "scenes' numbers into reflectance is wrong. Nothing was written."
        )


# ---------------------------------------------------------------------------
# I/O boundary
# ---------------------------------------------------------------------------


def download_sentinel2(
    region: str = "ethiopia",
    dest_dir: Path = DATA_DIR,
    year: int = 2023,
    max_cloud_cover: float = 20.0,
    workers: int = 16,
) -> None:
    """Download a Sentinel-2 NDVI composite for the named region.

    Skips download if the region's sentinel2_ndvi_{region}.tif already exists.
    Requires pystac-client: pip install groundshift[ingest]
    """
    try:
        import pystac_client
    except ImportError as exc:
        raise ImportError(
            "pystac-client is required for Sentinel-2 download. "
            "Install it with: pip install groundshift[ingest]"
        ) from exc

    if _all_files_present(dest_dir, region):
        print(f"Sentinel-2 data already present at {dest_dir} — skipping download.")
        return

    if region not in _REGION_BBOX:
        raise ValueError(f"Unknown region '{region}'. Available: {sorted(_REGION_BBOX)}")

    bbox = _REGION_BBOX[region]
    print(f"Querying Sentinel-2 L2A scenes for {region} ({year})...")
    catalog = pystac_client.Client.open(_STAC_URL)
    search = catalog.search(
        collections=[_COLLECTION],
        bbox=bbox,
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    assets = ("red", "nir", "scl")
    scenes, set_aside = scene_reader.https_only(
        [(i.id, {key: i.assets[key].href for key in assets}) for i in search.items()]
    )
    if not scenes:
        raise RuntimeError(
            f"No Sentinel-2 scenes found for {region} in {year} "
            f"with cloud cover < {max_cloud_cover}% "
            f"({scene_reader.describe_set_aside(set_aside)}). "
            "Try a higher cloud cover threshold."
        )

    aside = f" ({len(set_aside)} set aside: links not https)" if set_aside else ""
    print(f"  Found {len(scenes)} scenes{aside} — reading them onto 0.1 degree cells...")
    transform, shape = region_grid(bbox)
    cells, values, _, missing = scene_reader.read_scenes(
        scenes, _PRODUCT, transform, shape, workers=workers
    )
    if missing:
        print(f"  {len(missing)} scenes the store does not hold (404 Not Found): left out")
    red = median_by_cell(cells, values["red"], shape)
    nir = median_by_cell(cells, values["nir"], shape)
    ndvi = _ndvi_from_bands(red, nir)
    _refuse_impossible_ndvi(ndvi)

    y, x = cell_centres(bbox)
    out = xr.DataArray(ndvi.astype("float32"), dims=("y", "x"), coords={"y": y, "x": x})
    tags = {
        "catalog": f"{_STAC_URL} {_COLLECTION}",
        "year": str(year),
        "max_cloud_cover": str(max_cloud_cover),
        "scenes": str(len(scenes) - len(missing)),
        "set_aside": scene_reader.describe_set_aside(set_aside),
        "missing": scene_reader.describe_missing(missing),
        "reflectance": "DN / 10000 (Earth Search's pixels have ESA's offset applied)",
        "clear": "ESA scene classes 4, 5, 6 (vegetation, not vegetated, water)",
        "overviews": "bands x16, scene classes x8 (160 m pixels)",
        "composite": "NDVI of each cell's median red and median nir over the year's "
        "scenes; a scene's cell value is the mean reflectance of its clear pixels",
        "made_by": f"scripts/ingest/download_sentinel2.py on {date.today().isoformat()}",
        # The notice the Copernicus Sentinel data licence (rev. 1) asks for on
        # adapted or modified data (Delegated Regulation (EU) No 1159/2013, Art. 8).
        "attribution": f"Contains modified Copernicus Sentinel data {year}",
    }
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / _expected_filename(region)
    out.rio.write_crs("EPSG:4326").rio.to_raster(out_path, tags=tags)
    print(f"  -> {out_path}")
    print("Sentinel-2 download complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Sentinel-2 NDVI composite.")
    parser.add_argument("--region", default="ethiopia", choices=list(_REGION_BBOX))
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--max-cloud-cover", type=float, default=20.0)
    # Reads wait on the network, not the processor: 16 at once read Sentinel-2
    # at 8.8 scenes a second, 8 at 5.4 (December 2026).
    parser.add_argument("--workers", type=int, default=16, help="scenes read at once")
    args = parser.parse_args()
    download_sentinel2(
        region=args.region,
        year=args.year,
        max_cloud_cover=args.max_cloud_cover,
        workers=args.workers,
    )
