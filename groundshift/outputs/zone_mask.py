"""A zone mask as the map exporters read it (scripts/export_kmz.py, export_mbtiles.py).

A mask is 2-D, in degrees, with its coordinates named lat/lon, latitude/longitude
or y/x, the engine's own names, in either order. Each value is a cell centre's;
the cells are as wide as the spacing of the first two coordinates (the grid is
taken as regular), or one degree across a single row or column.
"""

import numpy as np
import xarray as xr

_LAT = ("lat", "latitude", "y")
_LON = ("lon", "longitude", "x")


def as_lat_lon(mask: xr.DataArray) -> xr.DataArray:
    """The mask with dimensions (lat, lon), in that order.

    Raises ValueError for a mask that is not 2-D or has no coordinates to place it.
    """
    lat = next((name for name in _LAT if name in mask.indexes), None)
    lon = next((name for name in _LON if name in mask.indexes), None)
    if mask.ndim != 2 or lat is None or lon is None:
        raise ValueError(
            "A zone mask is 2-D, with coordinates in degrees named lat/lon, "
            f"latitude/longitude or y/x; this one has dimensions {mask.dims}."
        )
    names = {old: new for old, new in ((lat, "lat"), (lon, "lon")) if old != new}
    return mask.rename(names).transpose("lat", "lon")


def cell_size(values: np.ndarray) -> float:
    """The spacing of the first two coordinates; one degree with only one."""
    return abs(float(values[1] - values[0])) if len(values) > 1 else 1.0


def extent(mask: xr.DataArray) -> tuple[float, float, float, float]:
    """(west, south, east, north) of the cells' outer edges, for a (lat, lon) mask."""
    lat, lon = mask["lat"].values, mask["lon"].values
    half_lat, half_lon = cell_size(lat) / 2, cell_size(lon) / 2
    return (
        float(lon.min()) - half_lon,
        float(lat.min()) - half_lat,
        float(lon.max()) + half_lon,
        float(lat.max()) + half_lat,
    )
