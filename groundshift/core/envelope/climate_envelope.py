"""A crop's climate suitability: its profile scored on one climate source.

compute_envelope scores the profile's thresholds (each a trapezoid, threshold.py;
together their minimum, scorer.py) and its seasons (the Ecocrop planting window,
GAEZ v4's winter test, crop types and perennials, each run on the source's
monthly climate; the best in each cell), and returns the smaller of the two:
0 to 1, NaN where there is no data. scored_variables and uses_et0 say what a
profile reads, so its provenance can name the data and methods behind it.
"""

import functools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

from groundshift.core.envelope.agro_climatic import AgroClimatic, ConstraintTables
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.crop_water import CropWater, SoilWater
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.et0 import REFERENCE_ET0
from groundshift.core.envelope.gaez_profile import (
    ANNUAL_MEAN,
    COLDEST_MONTH,
    EIGHTH_WARMEST,
    FOURTH_WARMEST,
    WARMEST_MONTH,
    MonthStats,
    ProfileSeason,
    in_thermal_climate,
)
from groundshift.core.envelope.perennial import PerennialSeason
from groundshift.core.envelope.profile_loader import envelope_scorer_from_profile
from groundshift.core.envelope.water import season_blocks
from groundshift.core.envelope.winter import WinterSeason
from groundshift.core.grid import require_same_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


def scored_variables(profile: dict) -> list[str]:
    """The named climate variables a profile scores (its seasons, if any,
    state their own definitions); altitude too when a season needs it to tell
    its thermal climate, the humidity a perennial's limits read, and
    REFERENCE_ET0 when anything scored reads ET0 (uses_et0), so the provenance
    names its method and data."""
    envelope = profile["climate_envelope"]
    variables = list((envelope.get("thresholds") or {}).keys())
    blocks = [envelope.get("winter_season") or {}, *(envelope.get("gaez_seasons") or [])]
    placed = any(block.get("not_in") for block in blocks)
    if placed and "altitude_m" not in variables:
        variables.append("altitude_m")
    for block in blocks:
        for limit in block.get("humidity") or []:
            if limit["variable"] not in variables:
                variables.append(limit["variable"])
    if uses_et0(profile):
        variables.append(REFERENCE_ET0)
    return variables


def uses_et0(profile: dict) -> bool:
    """Whether scoring the profile reads ET0: its dry months, a water balance or
    the agro-climatic wetness indicator, or the winter test's snow balance."""
    envelope = profile.get("climate_envelope") or {}
    if not envelope:
        return False
    if "dry_months" in (envelope.get("thresholds") or {}):
        return True
    return any(
        isinstance(season, WinterSeason) or season.water is not None or season.wetness is not None
        for _, season in profile_seasons(profile)
    )


def compute_envelope(
    profile: dict,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
) -> xr.DataArray:
    """The profile's suitability: the minimum over its thresholds and its season.

    The season is the Ecocrop planting window (core/envelope/ecocrop.py), the
    GAEZ winter-crop test (core/envelope/winter.py), a GAEZ crop type scored on
    its temperature profile (core/envelope/gaez_profile.py) or a GAEZ perennial
    scored over the year (core/envelope/perennial.py), or, when the
    profile has more than one, the best in each cell, as GAEZ v4 scores wheat
    ("the better of" spring wheat and its "winter, sub-tropical and tropical
    highland wheat"; Table 4-3). With a water_balance, each season is also
    judged on GAEZ v4's crop water balance for the crop type it names, and with
    agro_climatic_constraints on GAEZ v4's wetness and frost losses (fc3).

    Raises ValueError when the profile scores nothing, or judges too little or
    too much rain twice (a rainfall total beside a water balance or fc3)."""
    envelope = profile["climate_envelope"]
    _refuse_shortfall_judged_twice(envelope)
    _refuse_excess_judged_twice(envelope)
    scores = []
    variables = (envelope.get("thresholds") or {}).keys()
    if variables:
        scorer = envelope_scorer_from_profile(profile)
        scores.append(scorer.score({v: source.fetch(v, region, time_range) for v in variables}))
    seasons = [season for _, season in profile_seasons(profile)]
    if seasons:
        # Each season in its own thread: they are independent, and numpy releases
        # the interpreter while it computes. Returned in the profile's order, so the
        # best is taken exactly as one at a time would take it.
        with ThreadPoolExecutor(len(seasons), thread_name_prefix="season") as pool:
            seasons = list(
                pool.map(lambda s: _kept_to_its_climates(s, source, region, time_range), seasons)
            )
        require_same_grid(*seasons, what="The seasons of one profile")
        # Each cell takes its best season; fmax, unlike maximum, lets a season
        # with no score in a cell (NaN) leave the others' to stand.
        scores.append(functools.reduce(np.fmax, seasons))
    if not scores:
        raise ValueError("The profile has neither thresholds nor a growing season to score.")
    require_same_grid(*scores, what="The scores of one profile")
    return functools.reduce(np.minimum, scores)


def _refuse_shortfall_judged_twice(envelope: dict) -> None:
    # A water balance judges too little rain; so does a rainfall total's lower side.
    # A lower side at -inf (as for_water_regime leaves it, water.py) judges nothing.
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


def _refuse_excess_judged_twice(envelope: dict) -> None:
    # The agro-climatic constraints judge a long wet season; so does a rainfall
    # total's upper side.
    constraints = envelope.get("agro_climatic_constraints")
    if not constraints or not any(b.get("agro_climatic") for _, b in season_blocks(envelope)):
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
        if any(np.isfinite(float(bounds.get(k, np.inf))) for k in ("optimal_max", "viable_max"))
    ]
    if twice:
        raise ValueError(
            f"This profile judges too much rain twice, by GAEZ's agro-climatic constraints "
            f"and by {', '.join(twice)}: score it through for_water_regime "
            "(core/envelope/water.py), which keeps one (rainfall 'balance' or 'annual')."
        )


def profile_seasons(
    profile: dict,
) -> list[tuple[str, EcocropSeason | WinterSeason | ProfileSeason | PerennialSeason]]:
    """The profile's seasons with their labels, each with the water type it
    names when the profile has a water_balance (a perennial: the balance's soil,
    on which its growing period is counted), and the GAEZ crop type it names
    when it has agro_climatic_constraints."""
    envelope = profile["climate_envelope"]
    balance = envelope.get("water_balance")
    wetness = _constraints(envelope)

    def water(block: dict) -> CropWater | None:
        if not balance or not block.get("water"):
            return None
        return CropWater.from_profile(balance, block["water"])

    seasons = []
    if block := envelope.get("growing_season"):
        season = EcocropSeason.from_profile(block, water=water(block), wetness=wetness(block))
        seasons.append(("growing season", season))
    if block := envelope.get("winter_season"):
        season = WinterSeason.from_profile(block, water=water(block), wetness=wetness(block))
        seasons.append(("winter season", season))
    for block in envelope.get("gaez_seasons") or []:
        if block.get("method") == "gaez_perennial":
            soil = _soil(balance) if balance else None
            season = PerennialSeason.from_profile(block, soil=soil, wetness=wetness(block))
        else:
            season = ProfileSeason.from_profile(block, water=water(block), wetness=wetness(block))
        seasons.append((season.name, season))
    for _, season in seasons:
        if season.wetness is not None:
            # A crop type or cycle the tables lack stops the run here, by name.
            for cycle in season.cycle_names:
                season.wetness.losses(cycle)
    return seasons


def _constraints(envelope: dict):
    """A function giving a season block's agro-climatic constraints, or None for a
    block without them; GAEZ's tables are read once, when first needed."""
    constraints = envelope.get("agro_climatic_constraints")
    tables = []

    def wetness(block: dict) -> AgroClimatic | None:
        if not constraints or not block.get("agro_climatic"):
            return None
        balance = envelope.get("water_balance")
        if not balance:
            raise ValueError(
                "agro_climatic_constraints count the growing period on GAEZ's reference "
                "water balance: the profile needs a water_balance for its soil."
            )
        if not tables:
            tables.append(ConstraintTables.load())
        frost = block.get("frost_cycle_days")
        # for_water_regime (water.py) sets the regime; a profile scored as
        # written is rain-fed, the default run.
        return AgroClimatic(
            tables[0],
            block["agro_climatic"],
            constraints.get("regime", "rainfed"),
            constraints["input_level"],
            _soil(balance),
            frost_cycle=None if frost is None else str(frost),
        )

    return wetness


def _soil(balance: dict) -> SoilWater:
    return SoilWater(float(balance["soil_water_mm"]), float(balance["depletion_fraction"]))


def profile_season_score(
    block: dict,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
    water: CropWater | None = None,
) -> xr.DataArray:
    """A GAEZ crop type's score, 0 in the thermal climates GAEZ keeps it out of
    (Table A4-6.1; climates from Table 3-1, which needs altitude) and, if it
    names any, NaN where altitude is unknown."""
    season = ProfileSeason.from_profile(block, water=water)
    return _kept_to_its_climates(season, source, region, time_range)


def _kept_to_its_climates(
    season: EcocropSeason | WinterSeason | ProfileSeason | PerennialSeason,
    source: ClimateDataSource,
    region: BoundingBox,
    time_range: TimeRange,
) -> xr.DataArray:
    """The season's score on the source; if it names thermal climates it is kept
    out of (not_in), 0 there and NaN where altitude cannot place the cell."""
    if isinstance(season, PerennialSeason):
        # Its humidity limits read the source's held humidity (core/envelope/humidity.py).
        held = {v: source.fetch(v, region, time_range) for v in season.held_variables}
        calculator = season.calculator(held)
    else:
        calculator = season.calculator()
    score = source.compute(calculator, region, time_range)
    # An Ecocrop season has no not_in: it is never kept to thermal climates.
    if not getattr(season, "not_in", ()):
        return score
    stats = (COLDEST_MONTH, EIGHTH_WARMEST, FOURTH_WARMEST, WARMEST_MONTH, ANNUAL_MEAN)
    months = MonthStats(*(source.compute(c, region, time_range).values for c in stats))
    altitude = source.fetch("altitude_m", region, time_range)
    require_same_grid(score, altitude, what="A season and the altitude that places it")
    for climate in season.not_in:
        inside = in_thermal_climate(climate, months, altitude.values)
        score = score.where(~inside, 0.0)
    # A cell whose climate cannot be told (no altitude) cannot be placed: not scored.
    return score.where(np.isfinite(altitude.values))
