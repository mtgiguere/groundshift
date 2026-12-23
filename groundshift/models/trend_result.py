"""The Landsat NDVI trend (core/imagery/landsat_source.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class TrendResult:
    """Landsat NDVI trend per cell, NDVI per year (least-squares slope): below 0 the
    vegetation has declined over the archive, above 0 it has grown."""

    slope: xr.DataArray
