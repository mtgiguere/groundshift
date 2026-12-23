"""Reading a plugin's NetCDF layer, so every plugin reads its file the same way."""

from pathlib import Path

import xarray as xr

from groundshift.models.bounding_box import BoundingBox


def _step(coord: xr.DataArray) -> float:
    # A single cell has no spacing: the margin beyond the region is then 0.
    return abs(float(coord[1] - coord[0])) if coord.size > 1 else 0.0


def read_layer(path: Path, region: BoundingBox) -> xr.DataArray:
    """The file's first variable as y/x, north first, clipped to region; the file is closed.

    Files may run latitude either way (the retired plugins' ingest scripts
    wrote south to north). lat/lon coordinates are renamed y/x. One cell is
    kept beyond the region on each side, so the cells covering its edges are
    there when the layer is put on the score grid.
    """
    with xr.open_dataset(path) as ds:
        da = ds[list(ds.data_vars)[0]]
        if "lat" in da.coords:
            da = da.rename({"lat": "y", "lon": "x"})
        da = da.sortby("y", ascending=False).sortby("x")
        dy, dx = _step(da.y), _step(da.x)
        return da.sel(
            x=slice(region.min_lon - dx, region.max_lon + dx),
            y=slice(region.max_lat + dy, region.min_lat - dy),
        ).load()
