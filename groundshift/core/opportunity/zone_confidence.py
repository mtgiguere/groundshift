"""How sure a zone is: the signals that agree with it, counted on its own cells.

The CMIP6 projection that drew the zone is one signal, so a zone is at least
"low". The Landsat NDVI trend is a second where the zone's own cells point the
zone's way, greening for an opportunity zone and browning for a loss zone, by the
chosen rule (sign, size, significance or both; trend_rules.py): the zone is then
"medium". A trend fits a shift in climate but does
not prove one: irrigation, grazing and clearing change vegetation too.

The Sentinel-2 divergence is not counted. It is the score minus (NDVI + 1) / 2,
and bare ground already reads about 0.5, so it is negative wherever a crop scores
low: over Ethiopia its median was -0.38 to -0.60 for all seven crops (67-100% of
cells negative, December 2026). It would have agreed with every opportunity zone
and no loss zone, whatever the satellite saw. Describe still maps it.
"""

from __future__ import annotations

import xarray as xr

from groundshift.core.opportunity.trend_rules import ZoneJudge
from groundshift.models.describe_result import DescribeResult
from groundshift.models.zone_trend import ZoneTrend

GAINING, LOSING = 1, -1
_TIERS = {1: "low", 2: "medium"}


def zone_confidence(
    describe_result: DescribeResult,
    mask: xr.DataArray,
    direction: int,
    judge: ZoneJudge | None = None,
) -> str:
    """ "low" or "medium": the projection, and the zone's own Landsat trend if it
    points the zone's way (direction GAINING or LOSING) by the judge's rule (the
    default rule without one; core/opportunity/trend_rules.py)."""
    judge = judge or ZoneJudge(describe_result)
    return tier(judge, judge.evidence(mask), direction)


def tier(judge: ZoneJudge, evidence: ZoneTrend, direction: int) -> str:
    """The tier a zone's trend evidence earns by the judge's rule."""
    signals = 1  # the CMIP6 projection that drew the zone
    if judge.agrees(evidence, direction):
        signals += 1
    return _TIERS[signals]
