"""read_layer: a plugin's NetCDF layer, clipped to the region, north first.

The ingest scripts write latitude south to north (download_land_tenure.py,
download_cooperative_infra.py: np.arange from the south); slicing such a file
north to south once returned no rows at all.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.plugins.layer_io import read_layer

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)


def _write(path, lats, lons):
    values = np.add.outer(lats, lons / 1000)  # each cell knows where it is
    xr.DataArray(values, coords={"lat": lats, "lon": lons}, dims=["lat", "lon"]).to_dataset(
        name="v"
    ).to_netcdf(path)


@pytest.mark.parametrize("order", ["south to north", "north to south"])
def test_either_latitude_order_gives_the_region_north_first(tmp_path, order):
    lats = np.arange(-89.5, 90.0, 1.0)  # 1° cell centres, as download_land_tenure.py
    if order == "north to south":
        lats = lats[::-1]
    _write(tmp_path / "layer.nc", lats, np.arange(-179.5, 180.0, 1.0))
    layer = read_layer(tmp_path / "layer.nc", REGION)
    assert layer.dims == ("y", "x")
    assert layer.y.values[0] > layer.y.values[-1]
    assert layer.x.values[0] < layer.x.values[-1]
    # The cells covering the region's edges are kept, one cell beyond it.
    assert layer.y.values[0] == 15.5 and layer.y.values[-1] == 2.5
    assert layer.x.values[0] == 34.5 and layer.x.values[-1] == 42.5
    np.testing.assert_allclose(layer.sel(y=7.5, x=38.5).item(), 7.5 + 0.0385)
