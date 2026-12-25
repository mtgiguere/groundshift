"""Check the imagery downloads' cloud masking against full-resolution masking.

The downloads (scripts/ingest/download_sentinel2.py, download_landsat.py) read
each scene at an overview and mask clouds with the quality layer read at the
same pixel size (groundshift/core/imagery/scene_reader.py). That mask is only
approximate: a quality overview samples one pixel's flag, while a reflectance
overview mixes the pixels around it. This script measures what that costs. For
each scene it computes every 0.1 degree cell's NDVI twice, as the download reads
it and from every full-resolution pixel with its own flag (the truth), and
reports how far apart they are, over all cells and over the cells with cloud in
them, beside the same figures with no mask at all. --also-overview and
--also-grow add other settings to compare on the same scenes.

Scenes: three Sentinel-2 scenes of 2023 over Ethiopia with 8-20% cloud, from
different tiles; and Landsat 8 (2023), Landsat 7 (2015, with its scan-line gaps)
and Landsat 5 (2000) scenes over the south-west highlands with 10-30% cloud.
Reading a scene in full takes about a minute and a few hundred megabytes.

Usage:
    python -m scripts.check_imagery_mask sentinel2 --also-overview 8 --also-grow 1
    python -m scripts.check_imagery_mask landsat --also-overview 32 --also-grow 1
"""

import argparse
from dataclasses import replace
from datetime import datetime

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

from groundshift.core.imagery.scene_reader import _GDAL_ENV, Product, read_scene

_CLOUDY = 0.9  # a cell under this share of clear pixels has cloud in it


def _scene_grid(href: str) -> tuple[Affine, tuple[int, int]]:
    """The 0.1 degree cells around the scene's footprint."""
    with rasterio.open(href) as ds:
        w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
    w, s = np.floor(w * 10) / 10, np.floor(s * 10) / 10
    e, n = np.ceil(e * 10) / 10, np.ceil(n * 10) / 10
    return Affine(0.1, 0, w, 0, -0.1, n), (round((n - s) * 10), round((e - w) * 10))


def _onto(values, keep, src_transform, crs, transform, shape):
    source = values.astype("float32")
    source[~keep] = np.nan
    cells = np.full(shape, np.nan, dtype="float32")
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
    return cells


def _full_resolution(hrefs, product: Product, transform, shape, mask: bool):
    """Each band's mean reflectance per cell from every pixel, each with its own
    quality flag (read onto the band's pixels), and each cell's clear share."""
    bands, clear_share = {}, None
    with rasterio.Env(**_GDAL_ENV):
        for name, asset in product.bands.items():
            with rasterio.open(hrefs[asset]) as ds:
                values, src_transform, crs, nodata = ds.read(1), ds.transform, ds.crs, ds.nodata
            valid = values != nodata
            if product.valid is not None:
                valid &= (values >= product.valid[0]) & (values <= product.valid[1])
            with rasterio.open(hrefs[product.quality]) as q:
                flags = q.read(1, out_shape=values.shape, resampling=Resampling.nearest)
            clear = np.asarray(product.clear(flags), dtype=bool)
            keep = valid & clear if mask else valid
            cells = _onto(values, keep, src_transform, crs, transform, shape)
            bands[name] = cells * product.scale + product.offset
            if clear_share is None:
                clear_share = _onto(
                    clear.astype("uint8"), valid, src_transform, crs, transform, shape
                )
    return bands, clear_share


def _ndvi(bands):
    return (bands["nir"] - bands["red"]) / (bands["nir"] + bands["red"])


def _report(label, estimate, truth, clear_share):
    both = np.isfinite(truth) & np.isfinite(estimate)
    cloudy = both & (clear_share < _CLOUDY)
    gap = np.abs(estimate - truth)

    def stats(where):
        if not where.any():
            return "      -       -       -"
        g = gap[where]
        return f"{np.median(g):7.4f} {np.percentile(g, 95):7.4f} {g.max():7.4f}"

    missing = int(np.sum(np.isfinite(truth) & ~np.isfinite(estimate)))
    print(
        f"  {label:28s} {stats(both)} | {int(cloudy.sum()):4d} {stats(cloudy)} | "
        f"{missing} cells lost"
    )


def check_scene(name, hrefs, product: Product, variants: list[tuple[str, Product]]):
    transform, shape = _scene_grid(hrefs[product.bands["red"]])
    started = datetime.now()
    truth_bands, clear_share = _full_resolution(hrefs, product, transform, shape, mask=True)
    truth = _ndvi(truth_bands)
    print(
        f"\n{name}: {int(np.isfinite(clear_share).sum())} cells, "
        f"{np.nanmean(clear_share):.0%} of pixels clear; read in full in "
        f"{(datetime.now() - started).seconds} s"
    )
    print(f"  {'|NDVI - truth|':28s}  median     p95     max | cloudy cells: median p95 max")
    _report(
        "full resolution, no mask",
        _ndvi(_full_resolution(hrefs, product, transform, shape, mask=False)[0]),
        truth,
        clear_share,
    )
    for label, variant in variants:
        _report(label, _ndvi(read_scene(hrefs, variant, transform, shape)), truth, clear_share)


def _variants(product: Product, overviews: list[int], grows: list[int]):
    """The download's settings, the same with no mask, and the others asked for."""
    ratio = product.quality_overview / product.band_overview
    x = product.band_overview
    out = [
        (f"overview x{x}, no mask", replace(product, clear=lambda f: np.ones(f.shape, bool))),
        (f"overview x{x}, as downloaded", product),
    ]
    for factor in overviews:
        variant = replace(product, band_overview=factor, quality_overview=round(factor * ratio))
        out.append((f"overview x{factor}, masked", variant))
    for pixels in grows:
        out.append((f"overview x{x}, mask grown {pixels} px", replace(product, grow=pixels)))
    return out


def check_sentinel2(overviews, grows):
    import pystac_client

    from scripts.ingest import download_sentinel2 as s2

    catalog = pystac_client.Client.open(s2._STAC_URL)
    items = catalog.search(
        collections=[s2._COLLECTION],
        bbox=[34, 5, 42, 13],
        datetime="2023-01-01/2023-12-31",
        query={"eo:cloud_cover": {"gte": 8, "lt": 20}, "s2:nodata_pixel_percentage": {"lt": 5}},
        max_items=60,
    ).items()
    picks, tiles = [], set()
    for item in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
        cloud, tile = item.properties["eo:cloud_cover"], item.id.split("_")[1]
        last = picks[-1].properties["eo:cloud_cover"] if picks else -10
        if tile not in tiles and len(picks) < 3 and cloud > last + 3:
            picks.append(item)
            tiles.add(tile)
    for item in picks:
        hrefs = {key: item.assets[key].href for key in ("red", "nir", "scl")}
        name = f"{item.id}, {item.properties['eo:cloud_cover']:.1f}% cloud"
        check_scene(name, hrefs, s2._PRODUCT, _variants(s2._PRODUCT, overviews, grows))


def check_landsat(overviews, grows):
    import pystac_client

    from scripts.ingest import download_landsat as landsat

    catalog = pystac_client.Client.open(landsat._STAC_URL)
    sign = landsat._Signer()
    for platform, year in (("landsat-8", 2023), ("landsat-7", 2015), ("landsat-5", 2000)):
        item = next(
            catalog.search(
                collections=[landsat._COLLECTION],
                bbox=[36, 6, 40, 10],
                datetime=f"{year}-01-01/{year}-12-31",
                query={"eo:cloud_cover": {"gte": 10, "lt": 30}, "platform": {"eq": platform}},
                max_items=1,
            ).items()
        )
        hrefs = {key: sign(item.assets[key].href) for key in ("red", "nir08", "qa_pixel")}
        name = f"{item.id}, {item.properties['eo:cloud_cover']:.1f}% cloud"
        variants = _variants(landsat._PRODUCT, overviews, grows)
        check_scene(name, hrefs, landsat._PRODUCT, variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sensor", choices=["sentinel2", "landsat"])
    parser.add_argument(
        "--also-overview",
        type=int,
        nargs="*",
        default=[],
        metavar="FACTOR",
        help="also read the bands at these overviews, the quality layer to match",
    )
    parser.add_argument(
        "--also-grow",
        type=int,
        nargs="*",
        default=[],
        metavar="PIXELS",
        help="also grow the mask by this many pixels",
    )
    args = parser.parse_args()
    print(f"Checked {datetime.now():%Y-%m-%d}")
    check = check_sentinel2 if args.sensor == "sentinel2" else check_landsat
    check(args.also_overview, args.also_grow)
