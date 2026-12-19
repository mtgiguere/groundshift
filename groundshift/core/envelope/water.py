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
"""

import copy

WATER_REGIMES = ("rainfed", "irrigated")

# Variables that measure water rather than heat: rainfall totals (in mm) and
# dry months (rainfall against evaporation).
_WATER_VARIABLES = frozenset({"dry_months"})


def is_water_variable(name: str) -> bool:
    return name.endswith("_mm") or name in _WATER_VARIABLES


def for_water_regime(profile: dict, regime: str) -> dict:
    """The profile as scored under this water regime (a new dict)."""
    if regime not in WATER_REGIMES:
        raise ValueError(
            f"Unknown water regime '{regime}': choose one of {', '.join(WATER_REGIMES)}."
        )
    result = copy.deepcopy(profile)
    if regime == "rainfed":
        return result

    envelope = result["climate_envelope"]
    thresholds = envelope.get("thresholds") or {}
    dropped = [name for name in thresholds if is_water_variable(name)]
    for name in dropped:
        del thresholds[name]
    season = envelope.get("growing_season")
    if season and season.pop("season_rain_mm", None) is not None:
        dropped.append("season rainfall")
    if not thresholds and not season:
        raise ValueError(
            "An irrigated run leaves nothing left to score: this profile scores only rainfall."
        )
    for name in dropped:
        (result.get("uncited") or {}).pop(name, None)
    not_scored = result.setdefault("not_scored", {})
    limits = ", ".join(dropped) if dropped else "none in this profile"
    not_scored["water supply"] = (
        f"irrigated run: rainfall limits are not scored ({limits}); the score assumes "
        "irrigation water keeps coming. Whether it will (rivers, snowmelt, groundwater) "
        "is not assessed."
    )
    return result
