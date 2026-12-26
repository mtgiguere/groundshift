"""Opportunity zones (core/opportunity/gain_zone_detector.py)."""

from dataclasses import dataclass

import xarray as xr

from groundshift.models.zone_trend import ZoneTrend


@dataclass
class OpportunityZone:
    """One scenario and horizon's opportunity zone: a mask on the score grid, True in the
    zone, and the zone's confidence ("low" or "medium", core/opportunity/zone_confidence.py),
    and what its cells show of the Landsat trend (None without --imagery landsat)."""

    scenario: str
    horizon_year: int
    mask: xr.DataArray
    confidence: str
    trend: ZoneTrend | None = None


@dataclass
class OpportunityZoneResult:
    """One opportunity zone per scenario and horizon."""

    zones: list[OpportunityZone]
