import functools

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.crop_water import CropWater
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
    highland wheat"; Table 4-3). With a water_balance, each season is also
    judged on GAEZ v4's crop water balance for the crop type it names."""
    envelope = profile["climate_envelope"]
    _refuse_shortfall_judged_twice(envelope)
    scores = []
    variables = (envelope.get("thresholds") or {}).keys()
    if variables:
        scorer = envelope_scorer_from_profile(profile)
        scores.append(scorer.score({v: source.fetch(v, region, time_range) for v in variables}))
    seasons = []
    for _, season in profile_seasons(profile):
        if isinstance(season, ProfileSeason):
            seasons.append(_kept_to_its_climates(season, source, region, time_range))
        else:
            seasons.append(source.compute(season.calculator(), region, time_range))
    if seasons:
        require_same_grid(*seasons, what="The seasons of one profile")
        scores.append(functools.reduce(np.fmax, seasons))
    if not scores:
        raise ValueError("The profile has neither thresholds nor a growing season to score.")
    require_same_grid(*scores, what="The scores of one profile")
    return functools.reduce(np.minimum, scores)


def _refuse_shortfall_judged_twice(envelope: dict) -> None:
    # A water balance judges too little rain; so does a rainfall total's lower side.
    if not envelope.get("water_balance"):
        return
    limits = {
        name: bounds
        for name, bounds in (envelope.get("thresholds") or {}).items()
        if name.endswith("_mm")
    }
    if (envelope.get("growing_season") or {}).get("season_rain_mm"):
        limits["season rainfall"] = envelope["growing_season"]["season_rain_mm"]
    twice = [
        name
        for name, bounds in limits.items()
        if any(np.isfinite(float(bounds.get(k, -np.inf))) for k in ("viable_min", "optimal_min"))
    ]
    if twice:
        raise ValueError(
            f"This profile judges too little rain twice, by its water balance and by "
            f"{', '.join(twice)}: score it through for_water_regime (core/envelope/water.py), "
            "which keeps one (rainfall 'balance' or 'annual')."
        )


def profile_seasons(
    profile: dict,
) -> list[tuple[str, EcocropSeason | WinterSeason | ProfileSeason]]:
    """The profile's seasons with their labels, each with the water type it
    names when the profile has a water_balance."""
    envelope = profile["climate_envelope"]
    balance = envelope.get("water_balance")

    def water(block: dict) -> CropWater | None:
        if not balance or not block.get("water"):
            return None
        return CropWater.from_profile(balance, block["water"])

    seasons = []
    if block := envelope.get("growing_season"):
        seasons.append(("growing season", EcocropSeason.from_profile(block, water=water(block))))
    if block := envelope.get("winter_season"):
        seasons.append(("winter season", WinterSeason.from_profile(block, water=water(block))))
    if block := envelope.get("subtropical_season"):
        season = ProfileSeason.from_profile(block, water=water(block))
        seasons.append((season.name, season))
    return seasons


def profile_season_score(
    block: dict,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
    water: CropWater | None = None,
) -> xr.DataArray:
    """A GAEZ crop type's score, 0 in the thermal climates GAEZ keeps it out of
    (Table A4-6.1; climates from Table 3-1, which needs altitude)."""
    season = ProfileSeason.from_profile(block, water=water)
    return _kept_to_its_climates(season, source, region, time_range)


def _kept_to_its_climates(
    season: ProfileSeason, source: ClimateDataSource, region: BoundingBox, time_range: TimeRange
) -> xr.DataArray:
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
