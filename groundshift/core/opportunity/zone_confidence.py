"""How sure a zone is: the signals that agree with it, counted on its own cells.

The CMIP6 projection that drew the zone is one signal, so a zone is at least
"low". The Landsat NDVI trend is a second where the median slope over the zone's
own cells points the zone's way: greening for an opportunity zone, browning for
a loss zone; the zone is then "medium". A trend fits a shift in climate but does
not prove one: irrigation, grazing and clearing change vegetation too.

The Sentinel-2 divergence is not counted. It is the score minus (NDVI + 1) / 2,
and bare ground already reads about 0.5, so it is negative wherever a crop scores
low: over Ethiopia its median was -0.38 to -0.60 for all seven crops (67-100% of
cells negative, December 2026). It would have agreed with every opportunity zone
and no loss zone, whatever the satellite saw. Describe still maps it.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from groundshift.core.grid import on_grid, require_same_grid
from groundshift.models.describe_result import DescribeResult

GAINING, LOSING = 1, -1
_TIERS = {1: "low", 2: "medium"}


def trend_in_zone(describe_result: DescribeResult, mask: xr.DataArray) -> float | None:
    """The median Landsat NDVI trend over the zone's cells, put on the score's cells
    first (the area average of the trend cells each covers); None without a trend
    or without a trend value in the zone."""
    if describe_result.trend is None:
        return None
    score = describe_result.suitability.score
    slope = on_grid(describe_result.trend.slope, score)
    require_same_grid(score, slope, what="The score and the Landsat trend")
    values = np.asarray(slope.values)[np.asarray(mask.values, dtype=bool)]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def zone_confidence(describe_result: DescribeResult, mask: xr.DataArray, direction: int) -> str:
    """ "low" or "medium": the projection, and the zone's own Landsat trend if it
    points the zone's way (direction GAINING or LOSING)."""
    signals = 1  # the CMIP6 projection that drew the zone
    trend = trend_in_zone(describe_result, mask)
    if trend is not None and np.sign(trend) == direction:
        signals += 1
    return _TIERS[signals]
