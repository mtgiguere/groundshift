"""Reading a plugin's NetCDF layer, so every plugin closes its file the same way."""

from pathlib import Path

import xarray as xr

from groundshift.models.bounding_box import BoundingBox


def read_layer(path: Path, region: BoundingBox) -> xr.DataArray:
    """The file's first variable, as y/x, clipped to region and loaded; the file is closed."""
    with xr.open_dataset(path) as ds:
        da = ds[list(ds.data_vars)[0]]
        if "lat" in da.coords:
            da = da.rename({"lat": "y", "lon": "x"})
        return da.sel(
            x=slice(region.min_lon, region.max_lon),
            y=slice(region.max_lat, region.min_lat),
        ).load()
