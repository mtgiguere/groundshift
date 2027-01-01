"""One GAEZ crop type's score on its own, for tests that check a single season.

A run scores every season of a profile together (core/envelope/climate_envelope.py);
these tests isolate one, with the thermal climates GAEZ keeps it out of.
"""

import xarray as xr

from groundshift.core.envelope.climate_envelope import _kept_to_its_climates
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.gaez_profile import ProfileSeason
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


def one_season_score(
    block: dict, source: ClimateDataSource, region: BoundingBox, time_range: TimeRange
) -> xr.DataArray:
    """The season's score, 0 in the thermal climates GAEZ keeps it out of (Table
    A4-6.1; climates from Table 3-1, which needs altitude) and, if it names any, NaN
    where altitude is unknown."""
    return _kept_to_its_climates(ProfileSeason.from_profile(block), source, region, time_range)
