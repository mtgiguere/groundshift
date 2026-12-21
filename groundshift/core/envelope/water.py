"""Rain-fed and irrigated runs: two different questions, never mixed.

A rain-fed farm depends on the rain that falls on it, which climate change
alters directly. An irrigated farm depends on water from elsewhere (rivers,
snowmelt, glaciers, groundwater), which changes in other ways and partly
for reasons that are not climate (pumping, allocation). Heat and frost reach
both.

So a rain-fed run (the default) scores the profile as written, and an
irrigated run keeps temperature and frost but drops every rainfall limit,
saying that water supply is not assessed: its score means "the climate
suits the crop if the water keeps coming", nothing more. FAO GAEZ keeps the
same separation (rain-fed and irrigated water-supply settings).

A rain-fed run judges water one of two ways. "balance": GAEZ v4's crop water
balance for each season (crop_water.py), the default for a profile that has
one. It judges too little water, so it replaces the lower side of every rainfall
total (annual, or an Ecocrop season's), which would judge the same shortfall
twice; their upper side still judges too much rain, which the balance cannot see
(GAEZ judges wetness apart, by its agro-climatic constraints fc3, not modelled
here). Other water limits stay whole: dry months can mean a crop's need for a dry
season, not drought. "annual": the profile's rainfall limits as written (e.g.
FAO Ecocrop's annual rainfall), the default for a profile without a balance.
"""

import copy
import math

WATER_REGIMES = ("rainfed", "irrigated")
RAINFALL_METHODS = ("balance", "annual")
_SEASONS = ("growing_season", "winter_season", "subtropical_season")

# Variables that measure water rather than heat: rainfall totals (in mm) and
# dry months (rainfall against evaporation).
_WATER_VARIABLES = frozenset({"dry_months"})


def is_water_variable(name: str) -> bool:
    return name.endswith("_mm") or name in _WATER_VARIABLES


def for_water_regime(profile: dict, regime: str, rainfall: str | None = None) -> dict:
    """The profile as scored under this water regime (a new dict).

    rainfall picks how a rain-fed run judges water (RAINFALL_METHODS); None
    takes the profile's own: its water balance if it has one."""
    if regime not in WATER_REGIMES:
        raise ValueError(
            f"Unknown water regime '{regime}': choose one of {', '.join(WATER_REGIMES)}."
        )
    if rainfall is not None and rainfall not in RAINFALL_METHODS:
        raise ValueError(
            f"Unknown rainfall method '{rainfall}': choose one of {', '.join(RAINFALL_METHODS)}."
        )
    result = copy.deepcopy(profile)
    envelope = result["climate_envelope"]
    if regime == "rainfed":
        return _for_rainfall(result, rainfall)
    if rainfall is not None:
        raise ValueError(
            "The rainfall method applies to rain-fed runs; an irrigated run scores no rainfall."
        )

    dropped = _drop_rainfall_limits(result)
    if _drop_water_balance(envelope):
        dropped.append("the crop water balance")
    if not envelope.get("thresholds") and not any(envelope.get(s) for s in _SEASONS):
        raise ValueError(
            "An irrigated run leaves nothing left to score: this profile scores only rainfall."
        )
    not_scored = result.setdefault("not_scored", {})
    limits = ", ".join(dropped) if dropped else "no rainfall limits in this profile"
    not_scored["water supply"] = (
        f"irrigated run: rainfall is not scored ({limits}); the score assumes "
        "irrigation water keeps coming. Whether it will (rivers, snowmelt, groundwater) "
        "is not assessed."
    )
    return result


def _for_rainfall(profile: dict, rainfall: str | None) -> dict:
    envelope = profile["climate_envelope"]
    if rainfall is None:
        rainfall = "balance" if envelope.get("water_balance") else "annual"
    if rainfall == "annual":
        _drop_water_balance(envelope)
        return profile
    if not envelope.get("water_balance"):
        raise ValueError(
            "This profile has no water_balance, so its rainfall can only be judged by its "
            "rainfall limits (annual)."
        )
    _open_below(profile)
    return profile


def _open_below(profile: dict) -> None:
    """Remove the lower limits of every rainfall total, keeping the upper."""
    envelope = profile["climate_envelope"]
    totals = [
        bounds
        for name, bounds in (envelope.get("thresholds") or {}).items()
        if is_water_variable(name) and name.endswith("_mm")
    ]
    season = envelope.get("growing_season") or {}
    if season.get("season_rain_mm"):
        totals.append(season["season_rain_mm"])
    for bounds in totals:
        bounds["viable_min"] = bounds["optimal_min"] = -math.inf


def _drop_rainfall_limits(profile: dict) -> list[str]:
    """Remove the profile's rainfall limits; return what went."""
    envelope = profile["climate_envelope"]
    thresholds = envelope.get("thresholds") or {}
    dropped = [name for name in thresholds if is_water_variable(name)]
    for name in dropped:
        del thresholds[name]
    season = envelope.get("growing_season")
    if season and season.pop("season_rain_mm", None) is not None:
        dropped.append("season rainfall")
    for name in dropped:
        (profile.get("uncited") or {}).pop(name, None)
    return dropped


def _drop_water_balance(envelope: dict) -> bool:
    """Remove the water balance and the seasons' water types; True if there was one."""
    for name in _SEASONS:
        (envelope.get(name) or {}).pop("water", None)
    return envelope.pop("water_balance", None) is not None
