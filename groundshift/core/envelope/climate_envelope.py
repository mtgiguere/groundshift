import functools

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.profile_loader import envelope_scorer_from_profile
from groundshift.core.envelope.winter import WinterSeason
from groundshift.core.grid import require_same_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


def scored_variables(profile: dict) -> list[str]:
    """The named climate variables a profile scores (its growing season, if
    any, states its own definition)."""
    return list((profile["climate_envelope"].get("thresholds") or {}).keys())


def compute_envelope(
    profile: dict,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
) -> xr.DataArray:
    """The profile's suitability: the minimum over its thresholds and its season.

    The season is the Ecocrop planting window (core/envelope/ecocrop.py), the
    GAEZ winter-crop test (core/envelope/winter.py), or, when the profile has
    both, the better of the two in each cell, as GAEZ v4 scores wheat ("the
    better of" spring and winter wheat)."""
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
    if seasons:
        require_same_grid(*seasons, what="The seasons of one profile")
        scores.append(functools.reduce(np.fmax, seasons))
    if not scores:
        raise ValueError("The profile has neither thresholds nor a growing season to score.")
    require_same_grid(*scores, what="The scores of one profile")
    return functools.reduce(np.minimum, scores)
