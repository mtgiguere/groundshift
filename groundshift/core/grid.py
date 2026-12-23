"""One grid for everything combined cell by cell.

Plain xarray arithmetic keeps only the coordinates both operands share, so two
layers on different grids combine into an empty or patchy result without any
error. Every place that combines layers calls require_same_grid first, and a
layer on its own grid is put on the score's cells with on_grid. One exception:
the imagery divergence (core/imagery/divergence.py) subtracts Sentinel-2 NDVI
from the score as the NDVI comes, without either.
"""

import numpy as np
import rioxarray  # noqa: F401 — registers the .rio accessor on xr.DataArray
import xarray as xr
from rasterio.enums import Resampling


def _same_grid(arrays: list[xr.DataArray]) -> str | None:
    """xarray's message saying how the grids differ, or None when they are the same."""
    try:
        xr.align(*arrays, join="exact")
    except ValueError as exc:
        return str(exc)
    return None


def require_same_grid(*layers: object, what: str) -> None:
    """Raise ValueError unless every DataArray among `layers` has identical coordinates."""
    differs = _same_grid([layer for layer in layers if isinstance(layer, xr.DataArray)])
    if differs:
        raise ValueError(f"{what} must be on the same grid; their coordinates differ ({differs})")


def on_grid(layer: xr.DataArray, template: xr.DataArray) -> xr.DataArray:
    """`layer` on `template`'s cells, each the area average of the layer's cells it covers.

    A finer layer is averaged into each cell; a coarser one gives each cell the
    value of the cell it sits in. Averaging, not interpolating, keeps every value
    one the layer holds. Missing cells are left out of an average; a cell with
    none left is missing. A layer without a coordinate reference system is taken
    as longitude/latitude (EPSG:4326), as plugin NetCDFs are written. A layer
    already on the grid is returned as it is.
    """
    if _same_grid([layer, template]) is None:
        return layer
    if not {"x", "y"} <= set(layer.coords):
        raise ValueError("a layer without x/y coordinates cannot be put on the score grid")
    source = layer.astype("float64")
    if source.rio.crs is None:
        source = source.rio.write_crs("EPSG:4326")
    source = source.rio.write_nodata(np.nan, encoded=False)
    target = template if template.rio.crs is not None else template.rio.write_crs("EPSG:4326")
    # reproject_match gives the result the template's coordinates exactly, so
    # later arithmetic never drops a cell to rounding (tests/unit/core/test_grid.py).
    placed = source.rio.reproject_match(target, resampling=Resampling.average)
    return placed.drop_vars("spatial_ref", errors="ignore")
