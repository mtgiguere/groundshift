"""The Landsat NDVI trend (core/imagery/landsat_source.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class TrendResult:
    """Landsat NDVI trend per cell, NDVI per year (least-squares slope): below 0 the
    vegetation has declined over the archive, above 0 it has grown. yearly is each
    year's NDVI, (correction, year, y, x), with the correction the slope used in
    yearly.attrs["harmonize"]; None for a trend downloaded without it (before
    December 26, 2026), which only the sign rule of zone confidence can read."""

    slope: xr.DataArray
    yearly: xr.DataArray | None = None
