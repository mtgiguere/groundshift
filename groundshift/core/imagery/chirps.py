"""CHIRPS v3 monthly rain on the Landsat download's 0.1° cells, for RESTREND
(core/imagery/restrend.py).

scripts/ingest/download_chirps.py writes data/chirps/chirps_monthly_{region}.tif:
a band a month (named "YYYY-MM"), in mm, on CHIRPS's own 0.05° pixels, NaN where
CHIRPS has no value (the sea). The region's box lies on both grids, so each 0.1°
cell holds four whole pixels. Its rain is their mean, over those of the four with
a value: a cell on the coast gets the rain of its land, the part Landsat sees too.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATA_DIR = Path(__file__).parents[3] / "data" / "chirps"
# Written into every region file; monthly_rain checks it.
SOURCE_TAG = "CHIRPS v3.0 monthly (Climate Hazards Center, UC Santa Barbara)"
_DECIMALS = 6  # cell labels, as core/imagery/scene_reader.py rounds them


def chirps_path(region: str, base_dir: Path = DATA_DIR) -> Path:
    """The region's monthly rain file."""
    return Path(base_dir) / f"chirps_monthly_{region}.tif"


def monthly_rain(region: str, base_dir: Path = DATA_DIR) -> xr.DataArray:
    """The region's monthly rain (time, y, x) in mm on its 0.1° cells, y north to
    south. Raises FileNotFoundError without the region's file, and ValueError for
    a file download_chirps.py did not write."""
    import rasterio

    path = chirps_path(region, base_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"CHIRPS file not found: {path}. Run python scripts/ingest/download_chirps.py "
            f"--region {region}."
        )
    with rasterio.open(path) as ds:
        tags, names, transform = ds.tags(), ds.descriptions, ds.transform
        values = ds.read().astype(float)
    if tags.get("source") != SOURCE_TAG:
        raise ValueError(
            f"{path} was not written by scripts/ingest/download_chirps.py (its source tag "
            f"is {tags.get('source')!r}); run it again."
        )
    months, rows, cols = values.shape
    blocks = values.reshape(months, rows // 2, 2, cols // 2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a cell all at sea
        cells = np.nanmean(blocks, axis=(2, 4))
    step = 2 * transform.a
    y = np.round(transform.f - (np.arange(rows // 2) + 0.5) * step, _DECIMALS)
    x = np.round(transform.c + (np.arange(cols // 2) + 0.5) * step, _DECIMALS)
    return xr.DataArray(
        cells,
        dims=("time", "y", "x"),
        coords={"time": pd.to_datetime([f"{n}-01" for n in names]), "y": y, "x": x},
        attrs={"units": tags.get("units", ""), "source": SOURCE_TAG},
    )
