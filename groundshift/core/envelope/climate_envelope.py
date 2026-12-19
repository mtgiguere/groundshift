import functools

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.profile_loader import envelope_scorer_from_profile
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
    """The profile's suitability: the minimum over its thresholds and, when it
    has one, its growing season (Ecocrop planting window, core/envelope/ecocrop.py)."""
    envelope = profile["climate_envelope"]
    scores = []
    variables = (envelope.get("thresholds") or {}).keys()
    if variables:
        scorer = envelope_scorer_from_profile(profile)
        scores.append(scorer.score({v: source.fetch(v, region, time_range) for v in variables}))
    if envelope.get("growing_season"):
        season = EcocropSeason.from_profile(envelope["growing_season"])
        scores.append(source.compute(season.calculator(), region, time_range))
    if not scores:
        raise ValueError("The profile has neither thresholds nor a growing season to score.")
    require_same_grid(*scores, what="The scores of one profile")
    return functools.reduce(np.minimum, scores)
