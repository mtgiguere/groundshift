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
balance for each season (crop_water.py; a perennial's water factor comes from
its growing period on the balance's soil, perennial.py), the default for a
profile that has one. It judges too little water, so it replaces the lower
side of every rainfall total (annual, or an Ecocrop season's), which would
judge the same shortfall twice. Too much rain the balance cannot see: GAEZ
judges it apart, by its agro-climatic constraints fc3 (agro_climatic.py). A
profile with them has both sides of every rainfall total replaced, the totals
dropped; one without keeps their upper side to judge too much rain. Other
water limits stay whole: dry months can mean a crop's need for a dry season,
not drought. "annual": the profile's rainfall limits as written (e.g. FAO
Ecocrop's annual rainfall), the default for a profile without a balance; it
drops the balance and fc3 alike.

An irrigated run keeps fc3, on GAEZ's irrigated tables: a long wet season brings
pests, disease and wet fields to irrigated land too, and its growing period
comes from GAEZ's reference water balance, so the balance's soil stays for it
while no season is judged on water.
"""

import copy
import math

WATER_REGIMES = ("rainfed", "irrigated")
RAINFALL_METHODS = ("balance", "annual")


def season_blocks(envelope: dict) -> list[tuple[str, dict]]:
    """A climate envelope's seasons, each with the name it is reported under: the
    Ecocrop growing season, the winter season and each of the GAEZ crop types."""
    blocks = [(n, envelope[n]) for n in ("growing_season", "winter_season") if envelope.get(n)]
    seasons = envelope.get("gaez_seasons") or []
    if isinstance(seasons, list):
        blocks += [(f"gaez_seasons '{b.get('name')}'", b) for b in seasons if isinstance(b, dict)]
    return blocks


# Variables that measure water rather than heat: rainfall totals (in mm) and
# dry months (rainfall against evaporation).
_WATER_VARIABLES = frozenset({"dry_months"})


def is_water_variable(name: str) -> bool:
    """Whether a threshold variable measures water: a rainfall total or dry months."""
    return name.endswith("_mm") or name in _WATER_VARIABLES


def for_water_regime(profile: dict, regime: str, rainfall: str | None = None) -> dict:
    """The profile as scored under this water regime (a new dict).

    rainfall picks how a rain-fed run judges water (RAINFALL_METHODS); None
    takes the profile's own: its water balance if it has one.

    Raises ValueError for an unknown regime or rainfall method, a rainfall
    method on an irrigated run, "balance" for a profile without a water_balance,
    or an irrigated run that would leave nothing to score."""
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
    constraints = envelope.get("agro_climatic_constraints")
    if constraints:
        constraints["regime"] = "irrigated"
        if _keep_reference_soil(envelope):
            dropped.append("the crop water balance")
    elif _drop_water_balance(envelope):
        dropped.append("the crop water balance")
    if not envelope.get("thresholds") and not season_blocks(envelope):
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
    if constraints:
        not_scored["water supply"] += (
            " A long wet season is still judged, by GAEZ v4's agro-climatic constraints "
            "for irrigated land (pests, diseases, wet fields)."
        )
    return result


def _for_rainfall(profile: dict, rainfall: str | None) -> dict:
    """Turn the (already copied) profile into its rain-fed form, in place."""
    envelope = profile["climate_envelope"]
    if rainfall is None:
        rainfall = "balance" if envelope.get("water_balance") else "annual"
    if rainfall == "annual":
        _drop_water_balance(envelope)
        _drop_constraints(envelope)
        return profile
    if not envelope.get("water_balance"):
        raise ValueError(
            "This profile has no water_balance, so its rainfall can only be judged by its "
            "rainfall limits (annual)."
        )
    if constraints := envelope.get("agro_climatic_constraints"):
        constraints["regime"] = "rainfed"
        _drop_rainfall_totals(profile)
    else:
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


def _drop_rainfall_totals(profile: dict) -> None:
    """Remove every rainfall total, both sides judged by the balance and fc3."""
    envelope = profile["climate_envelope"]
    thresholds = envelope.get("thresholds") or {}
    totals = [name for name in thresholds if is_water_variable(name) and name.endswith("_mm")]
    for name in totals:
        del thresholds[name]
        (profile.get("uncited") or {}).pop(name, None)
    (envelope.get("growing_season") or {}).pop("season_rain_mm", None)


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


def _drop_constraints(envelope: dict) -> None:
    """Remove the agro-climatic constraints and the seasons' GAEZ crop types."""
    for _, block in season_blocks(envelope):
        block.pop("agro_climatic", None)
    envelope.pop("agro_climatic_constraints", None)


def _keep_reference_soil(envelope: dict) -> bool:
    """Keep only the balance's soil, for GAEZ's reference balance; True if there was one."""
    for _, block in season_blocks(envelope):
        block.pop("water", None)
    balance = envelope.get("water_balance")
    if not balance:
        return False
    balance.pop("crop_types", None)
    return True


def _drop_water_balance(envelope: dict) -> bool:
    """Remove the water balance and the seasons' water types; True if there was one."""
    for _, block in season_blocks(envelope):
        block.pop("water", None)
    return envelope.pop("water_balance", None) is not None
