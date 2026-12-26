"""Opportunity zones (core/opportunity/gain_zone_detector.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class OpportunityZone:
    """One scenario and horizon's opportunity zone: a mask on the score grid, True in the
    zone, and the zone's confidence ("low" or "medium", core/opportunity/zone_confidence.py)."""

    scenario: str
    horizon_year: int
    mask: xr.DataArray
    confidence: str


@dataclass
class OpportunityZoneResult:
    """One opportunity zone per scenario and horizon."""

    zones: list[OpportunityZone]
