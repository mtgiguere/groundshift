"""Monthly climates for unit tests: twelve months on one cell, as the engine reads them.

Each test module keeps its own place and defaults (a latitude, a diurnal range)
and builds its climate here, so the grid layout (month, y, x) and the months'
coordinates are written once.
"""

import numpy as np
import xarray as xr

from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.monthly import MonthlyClimate


def months_on_cell(values, *, y: float = 0.0, x: float = 0.0) -> xr.DataArray:
    """Twelve monthly values, January first, on one cell: dims (month, y, x). A single
    value is used for every month."""
    months = np.broadcast_to(np.asarray(values, dtype="float64"), (12,))
    return xr.DataArray(
        months.reshape(12, 1, 1).copy(),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [y], "x": [x]},
    )


def one_cell_climate(
    *, tmin, tmax, prec=0.0, y: float = 0.0, x: float = 0.0, hargreaves: bool = False
) -> MonthlyClimate:
    """A climate on one cell from monthly minimum and maximum temperature (°C) and
    precipitation (mm). With hargreaves, it carries ET0 by Hargreaves, the method the
    expected values in those tests were worked out on."""
    climate = MonthlyClimate(
        tmin=months_on_cell(tmin, y=y, x=x),
        tmax=months_on_cell(tmax, y=y, x=x),
        prec=months_on_cell(prec, y=y, x=x),
    )
    return climate.with_et0(hargreaves_monthly(climate)) if hargreaves else climate
