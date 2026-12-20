import functools

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.gaez_profile import (
    ANNUAL_MEAN,
    COLDEST_MONTH,
    ProfileSeason,
    in_thermal_climate,
)
from groundshift.core.envelope.profile_loader import envelope_scorer_from_profile
from groundshift.core.envelope.winter import WinterSeason
from groundshift.core.grid import require_same_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


def scored_variables(profile: dict) -> list[str]:
    """The named climate variables a profile scores (its seasons, if any,
    state their own definitions); altitude too when a season needs it to tell
    its thermal climate."""
    envelope = profile["climate_envelope"]
    variables = list((envelope.get("thresholds") or {}).keys())
    season = envelope.get("subtropical_season")
    if season and season.get("not_in") and "altitude_m" not in variables:
        variables.append("altitude_m")
    return variables


def compute_envelope(
    profile: dict,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
) -> xr.DataArray:
    """The profile's suitability: the minimum over its thresholds and its season.

    The season is the Ecocrop planting window (core/envelope/ecocrop.py), the
    GAEZ winter-crop test (core/envelope/winter.py), a GAEZ crop type scored on
    its temperature profile (core/envelope/gaez_profile.py), or, when the
    profile has more than one, the best in each cell, as GAEZ v4 scores wheat
    ("the better of" spring wheat and its "winter, sub-tropical and tropical
    highland wheat"; Table 4-3)."""
    envelope = profile["climate_envelope"]
    scores = []
    variables = (envelope.get("thresholds") or {}).keys()
    if variables:
        scorer = envelope_scorer_from_profile(profile)
        scores.append(scorer.score({v: source.fetch(v, region, time_range) for v in variables}))
    seasons = []
    if envelope.get("growing_season"):
        season = EcocropSeason.from_profile(envelope["growing_season"])
        seasons.append(source.compute(season.calculator(), region, time_range))
    if envelope.get("winter_season"):
        winter = WinterSeason.from_profile(envelope["winter_season"])
        seasons.append(source.compute(winter.calculator(), region, time_range))
    if envelope.get("subtropical_season"):
        seasons.append(
            profile_season_score(envelope["subtropical_season"], source, region, time_range)
        )
    if seasons:
        require_same_grid(*seasons, what="The seasons of one profile")
        scores.append(functools.reduce(np.fmax, seasons))
    if not scores:
        raise ValueError("The profile has neither thresholds nor a growing season to score.")
    require_same_grid(*scores, what="The scores of one profile")
    return functools.reduce(np.minimum, scores)


def profile_season_score(
    block: dict, source: ClimateDataSource, region: BoundingBox, time_range: TimeRange
) -> xr.DataArray:
    """A GAEZ crop type's score, 0 in the thermal climates GAEZ keeps it out of
    (Table A4-6.1; climates from Table 3-1, which needs altitude)."""
    season = ProfileSeason.from_profile(block)
    score = source.compute(season.calculator(), region, time_range)
    if not season.not_in:
        return score
    coldest = source.compute(COLDEST_MONTH, region, time_range)
    annual = source.compute(ANNUAL_MEAN, region, time_range)
    altitude = source.fetch("altitude_m", region, time_range)
    require_same_grid(score, altitude, what="A season and the altitude that places it")
    for climate in season.not_in:
        inside = in_thermal_climate(climate, coldest.values, annual.values, altitude.values)
        score = score.where(~inside, 0.0)
    return score
