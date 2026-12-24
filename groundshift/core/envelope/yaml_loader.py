"""Load a crop profile (crop_profiles/*.yaml) and refuse what can't be true.

The I/O boundary for profiles. Every block is checked before anything is
scored: thresholds end in their unit, are in order and cite a source (or say
under uncited why none exists); seasons, the water balance, the agro-climatic
constraints and the calibration anchors are each complete and possible. What
might not be true runs, and caveats.py says so with every result.
"""

import math
from pathlib import Path

import yaml

# Threshold variable names end in their unit, so any data source and any
# profile can be checked against each other.
# _index: a dimensionless ratio from 0 to 1 (frost_index).
# _fraction: a share from 0 to 1 (relative humidity).
_UNIT_SUFFIXES = ("_c", "_mm", "_m", "_months", "_index", "_fraction")

# No crop threshold for air temperature is plausible above this (the hottest
# air temperature ever recorded is about 57 °C). A larger value is almost
# certainly Fahrenheit. A backstop only: Fahrenheit values below 60 (a cold
# crop) cannot be told apart from Celsius, which is why the name's _c matters.
# _check_units compares the absolute value, so a threshold below -60 is refused too.
_MAX_PLAUSIBLE_CELSIUS = 60.0


def load_profile_from_yaml(path: Path) -> dict:
    """The profile as a dict, checked: ValueError, saying why, for what can't be true."""
    with open(path, encoding="utf-8") as f:
        profile = yaml.safe_load(f)
    _check_units(profile)
    _check_order(profile)
    _check_provenance(profile)
    _check_growing_season(profile)
    _check_winter_season(profile)
    _check_gaez_seasons(profile)
    _check_water_balance(profile)
    _check_agro_climatic(profile)
    _check_anchors(profile)
    return profile


def _check_anchors(profile: dict) -> None:
    """An anchor's water regime is known, and an irrigated one says how we know;
    an elevation band is two numbers and says where it comes from."""
    for anchor in profile.get("calibration_anchors") or []:
        water = anchor.get("water", "rainfed")
        if water not in ("rainfed", "irrigated"):
            raise ValueError(
                f"anchor '{anchor.get('id')}': water '{water}' is unknown; "
                "use one of rainfed, irrigated."
            )
        if water == "irrigated" and not str(anchor.get("water_source") or "").strip():
            raise ValueError(
                f"anchor '{anchor.get('id')}' is marked irrigated: give a water_source "
                "saying how we know."
            )
        if "elevation_m" in anchor:
            band = anchor["elevation_m"]
            numbers = isinstance(band, list) and len(band) == 2
            numbers = numbers and all(
                isinstance(v, int | float) and not isinstance(v, bool) for v in band
            )
            if not numbers:
                raise ValueError(
                    f"anchor '{anchor.get('id')}': elevation_m must be two numbers, "
                    f"[low, high] in metres, got {band!r}"
                )
            if not str(anchor.get("elevation_source") or "").strip():
                raise ValueError(
                    f"anchor '{anchor.get('id')}' is judged within an elevation band: give an "
                    "elevation_source saying where the band comes from."
                )


def _check_growing_season(profile: dict) -> None:
    """An Ecocrop growing season (core/envelope/ecocrop.py) that can be true."""
    season = (profile.get("climate_envelope") or {}).get("growing_season")
    if not season:
        return
    if season.get("method") != "ecocrop":
        raise ValueError(
            f"growing_season: method '{season.get('method')}' is unknown; the method is 'ecocrop'."
        )
    cycle = season.get("crop_cycle_days") or {}
    low, high = float(cycle.get("min", 0)), float(cycle.get("max", 0))
    if not 1 <= low <= high <= 366:
        raise ValueError("growing_season: crop_cycle_days must have 1 <= min <= max <= 366 days.")
    for limits in ("mean_temp_c", "season_rain_mm"):
        if limits == "season_rain_mm" and not season.get(limits):
            continue  # optional: rainfall may be scored as a threshold instead
        values = [float((season.get(limits) or {})[key]) for key in _ORDER]
        if values != sorted(values):
            raise ValueError(
                f"growing_season: '{limits}' is out of order: it must rise "
                "viable_min <= optimal_min <= optimal_max <= viable_max."
            )
    if min(float(v) for v in (season.get("season_rain_mm") or {0: 0}).values()) < 0:
        raise ValueError("growing_season: season_rain_mm cannot be negative.")
    cited = profile.get("threshold_sources") or {}
    if not str(cited.get("growing_season") or "").strip() and "growing_season" not in (
        profile.get("uncited") or {}
    ):
        raise ValueError(
            "'growing_season' has no citation in threshold_sources and no reason "
            "under uncited: say where the numbers came from, or that nobody knows."
        )


def _check_winter_season(profile: dict) -> None:
    """A GAEZ winter season (core/envelope/winter.py) that can be true."""
    season = (profile.get("climate_envelope") or {}).get("winter_season")
    if not season:
        return
    if season.get("method") != "gaez_winter":
        raise ValueError(
            f"winter_season: method '{season.get('method')}' is unknown; "
            "the method is 'gaez_winter'."
        )
    if not 1 <= int(season["dormancy_max_days"]) <= 365:
        raise ValueError("winter_season: dormancy_max_days must be 1 to 365.")
    _check_thermal_climates(season, "winter_season")
    kill = season["cold_kill_c"]
    if float(kill["continental"]) > float(kill["oceanic"]):
        raise ValueError(
            "winter_season: cold_kill_c continental must be at or below oceanic "
            "(continental winters are survived colder in GAEZ)."
        )
    vern = season["vernalization"]
    if not float(vern["tvn"]) < float(vern["tvopt"]) < float(vern["tvx"]):
        raise ValueError("winter_season: vernalization needs tvn < tvopt < tvx.")
    if not 0 <= float(vern["vd0"]) < float(vern["vd100"]):
        raise ValueError("winter_season: vernalization needs 0 <= vd0 < vd100.")
    if int(vern["after_days"]) < 0:
        raise ValueError("winter_season: vernalization after_days cannot be negative.")
    cycles = season.get("cycles") or []
    if not cycles:
        raise ValueError("winter_season: give at least one crop cycle.")
    for cycle in cycles:
        pre, post = int(cycle["pre_days"]), int(cycle["post_days"])
        if pre < 1 or post < 1 or pre + post > 365:
            raise ValueError(
                "winter_season: each cycle needs pre_days, post_days >= 1, together <= 365."
            )
        heat = [float(v) for v in cycle["heat_units"]]
        if len(heat) != 4 or heat != sorted(heat) or heat[0] == heat[1] or heat[2] == heat[3]:
            raise ValueError(
                "winter_season: heat_units must be four rising numbers: range low, "
                "optimum low, optimum high, range high (the range wider than the optimum)."
            )
    cited = profile.get("threshold_sources") or {}
    if not str(cited.get("winter_season") or "").strip() and "winter_season" not in (
        profile.get("uncited") or {}
    ):
        raise ValueError(
            "'winter_season' has no citation in threshold_sources and no reason "
            "under uncited: say where the numbers came from, or that nobody knows."
        )


def _check_gaez_seasons(profile: dict) -> None:
    """GAEZ crop types on their temperature profiles (core/envelope/gaez_profile.py)
    that can be true, each with its own name."""
    envelope = profile.get("climate_envelope") or {}
    if "subtropical_season" in envelope:
        raise ValueError(
            "subtropical_season is now an entry of gaez_seasons, a list of GAEZ crop types: "
            "move the block under gaez_seasons as '- method: gaez_profile ...', and its "
            "citation to threshold_sources: gaez_seasons."
        )
    key = "gaez_seasons"
    seasons = envelope.get(key)
    if not seasons:
        return
    if not isinstance(seasons, list):
        raise ValueError(f"{key}: give a list of GAEZ crop types ('- method: gaez_profile ...').")
    names = [str(s.get("name")) for s in seasons]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"{key}: each crop type needs its own name; {', '.join(twice)} repeats.")
    for season in seasons:
        _check_gaez_season(season, f"{key} '{season.get('name')}'")
    cited = profile.get("threshold_sources") or {}
    if not str(cited.get(key) or "").strip() and key not in (profile.get("uncited") or {}):
        raise ValueError(
            f"'{key}' has no citation in threshold_sources and no reason under uncited: "
            "say where the numbers came from, or that nobody knows."
        )


def _check_gaez_season(season: dict, key: str) -> None:
    """One gaez_seasons entry: an annual crop type (gaez_profile) or a perennial."""
    if season.get("method") == "gaez_perennial":
        _check_perennial_season(season, key)
        return
    if season.get("method") != "gaez_profile":
        raise ValueError(
            f"{key}: method '{season.get('method')}' is unknown; use 'gaez_profile' (an annual "
            "crop type, sown) or 'gaez_perennial' (a perennial, scored over the year)."
        )
    if season.get("trend") not in (None, "upward", "downward"):
        raise ValueError(
            f"{key}: trend '{season.get('trend')}' is unknown; use upward or downward."
        )
    _check_thermal_climates(season, key)
    lgpt5 = season.get("lgpt5_min_days")
    if lgpt5 is not None and not 0 <= int(lgpt5) <= 365:
        raise ValueError(f"{key}: lgpt5_min_days must be 0 to 365.")
    if season.get("min_temp_days") is not None:
        _check_min_temp_days(season["min_temp_days"], f"{key}: min_temp_days")
    cycles = season.get("cycles") or []
    if not cycles:
        raise ValueError(f"{key}: give at least one crop cycle.")
    for cycle in cycles:
        if not 1 <= int(cycle["days"]) <= 365:
            raise ValueError(f"{key}: each cycle's days must be 1 to 365.")
        _check_heat_units(cycle["heat_units"], key)
    _check_class_constraints(season.get("constraints") or [], key)


def _check_perennial_season(season: dict, key: str) -> None:
    """A GAEZ perennial (core/envelope/perennial.py) that can be true."""
    _check_thermal_climates(season, key)
    days = season.get("cycle_days")
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 365:
        raise ValueError(
            f"{key}: cycle_days must be the crop's cycle, 1 to 365 days (GAEZ v4 Table A4-6.1)."
        )
    _check_heat_units(season.get("heat_units"), key)
    _check_class_constraints(season.get("constraints") or [], key)
    for limit in season.get("humidity") or []:
        _check_humidity_limit(limit, key)
    water = season.get("water")
    if water is not None:
        days = _numbers(water.get("harvest_index") if isinstance(water, dict) else None, 2)
        if days is None or days[0] < 0 or days[1] <= 0:
            raise ValueError(
                f"{key}: water needs harvest_index, GAEZ v4's alpha and beta in days (Table "
                "4-1): alpha at least 0, beta above 0."
            )
    frost = season.get("frost_cycle_days")
    if frost is not None and (
        isinstance(frost, bool) or not isinstance(frost, int) or not 1 <= frost <= 365
    ):
        raise ValueError(
            f"{key}: frost_cycle_days must be 1 to 365: the cycle GAEZ v4 Table A5-1.5 lists "
            "the crop's frost row under."
        )


def _check_heat_units(values, key: str) -> None:
    """GAEZ's heat units (degree-days above 0 °C): range low, optimum low,
    optimum high, range high, rising, the range wider than the optimum."""
    heat = _numbers(values, 4)
    if heat is None or heat != sorted(heat) or heat[0] == heat[1] or heat[2] == heat[3]:
        raise ValueError(
            f"{key}: heat_units must be four rising numbers: range low, optimum low, "
            "optimum high, range high (the range wider than the optimum)."
        )


def _check_class_constraints(constraints: list, key: str) -> None:
    """Days in GAEZ's temperature classes, as fractions of the cycle (of the year,
    for a perennial), each with its three thresholds in order."""
    from groundshift.core.envelope.gaez_profile import CLASSES

    for constraint in constraints:
        unknown = [c for c in constraint.get("days_in") or [] if c not in CLASSES]
        if unknown or not constraint.get("days_in"):
            raise ValueError(
                f"{key}: unknown temperature classes {unknown}; use L1a-L9b (GAEZ v4 "
                "Table A4-3.1: L1 above 30 °C ... L9 below -5 °C, a rising, b falling)."
            )
        at_most = "at_most" in constraint
        values = constraint.get("at_most" if at_most else "at_least") or []
        if len(values) != 3:
            raise ValueError(
                f"{key}: each constraint needs three thresholds: optimum, sub-optimum, "
                "not suitable (null for none)."
            )
        if _numbers(list(values[:2]), 2) is None or (
            values[2] is not None and _numbers([values[2]], 1) is None
        ):
            raise ValueError(
                f"{key}: the optimum and sub-optimum thresholds must be numbers; only not "
                "suitable may be null (none)."
            )
        if any(v is not None and not 0 <= float(v) <= 1 for v in values):
            raise ValueError(
                f"{key}: constraint thresholds are fractions of the cycle (the year, for a "
                "perennial), 0 to 1."
            )
        _check_three(values, at_most, key)


def _check_three(values: list, at_most: bool, key: str) -> None:
    """Optimum, sub-optimum and not suitable, each at or beyond the last."""
    optimum, sub_optimum, not_suitable = values
    sign = 1 if at_most else -1
    if sign * (float(sub_optimum) - float(optimum)) < 0:
        order = "optimum <= sub-optimum" if at_most else "optimum >= sub-optimum"
        raise ValueError(f"{key}: the sub-optimum threshold must lie beyond the optimum ({order}).")
    if not_suitable is not None and sign * (float(not_suitable) - float(sub_optimum)) < 0:
        raise ValueError(
            f"{key}: the not suitable threshold must lie at or beyond the sub-optimum."
        )


def _check_humidity_limit(limit: dict, key: str) -> None:
    """GAEZ's RHavg or RHmin (core/envelope/humidity.py) with three thresholds, 0 to 1."""
    from groundshift.core.envelope.humidity import HELD_VARIABLES

    variable = limit.get("variable")
    if variable not in HELD_VARIABLES:
        raise ValueError(
            f"{key}: humidity variable '{variable}' is unknown; use {', '.join(HELD_VARIABLES)} "
            "(GAEZ v4's RHavg and RHmin)."
        )
    at_most = "at_most" in limit
    values = limit.get("at_most" if at_most else "at_least")
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(
            f"{key}: each humidity limit needs three thresholds: optimum, sub-optimum, "
            "not suitable."
        )
    if values[2] is None:
        raise ValueError(
            f"{key}: a humidity limit needs its not suitable threshold: GAEZ's Type A "
            "function falls to 0 there."
        )
    if _numbers(values, 3) is None:
        raise ValueError(f"{key}: humidity thresholds must be numbers.")
    if any(not 0 <= float(v) <= 1 for v in values):
        raise ValueError(f"{key}: relative humidity runs 0 to 1 (a percentage?).")
    _check_three(values, at_most, key)


def _check_thermal_climates(season: dict, key: str) -> None:
    """The thermal climates a season is kept out of (not_in) are GAEZ's (Table 3-1)."""
    from groundshift.core.envelope.gaez_profile import THERMAL_CLIMATES

    unknown = [c for c in season.get("not_in") or [] if c not in THERMAL_CLIMATES]
    if unknown:
        raise ValueError(
            f"{key}: thermal climates {unknown} are unknown; known: {', '.join(THERMAL_CLIMATES)}."
        )


def _check_min_temp_days(block, key: str) -> None:
    """Days a year with a minimum below a limit, at least (GAEZ's NDN16)."""
    below = block.get("below_c") if isinstance(block, dict) else None
    if isinstance(below, bool) or not isinstance(below, int | float):
        raise ValueError(f"{key} needs below_c, the minimum temperature (°C) a day counts below.")
    if "at_least" not in block:
        raise ValueError(f"{key} counts days at_least: optimum, sub-optimum, not suitable.")
    values = block["at_least"]
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(
            f"{key}: at_least needs three day counts: optimum, sub-optimum, not suitable "
            "(null for none)."
        )
    optimum, sub_optimum, not_suitable = values
    counts = [optimum, sub_optimum] + ([] if not_suitable is None else [not_suitable])
    if any(isinstance(v, bool) or not isinstance(v, int | float) for v in counts) or not all(
        0 <= v <= 365 for v in counts
    ):
        raise ValueError(f"{key}: day counts must be 0 to 365.")
    if sub_optimum > optimum:
        raise ValueError(
            f"{key}: the sub-optimum threshold must lie beyond the optimum "
            "(optimum >= sub-optimum)."
        )
    if not_suitable is not None and not_suitable > sub_optimum:
        raise ValueError(
            f"{key}: the not suitable threshold must lie at or beyond the sub-optimum."
        )


def _numbers(values, count: int) -> list[float] | None:
    """A list of exactly `count` numbers as floats, or None (YAML true/false is no number)."""
    if not isinstance(values, list) or len(values) != count:
        return None
    if any(isinstance(v, bool) or not isinstance(v, int | float) for v in values):
        return None
    return [float(v) for v in values]


def _check_water_balance(profile: dict) -> None:
    """GAEZ v4's crop water balance (core/envelope/crop_water.py) that can be true,
    and a crop type for every season it judges."""
    from groundshift.core.envelope.water import season_blocks

    key = "water_balance"
    envelope = profile.get("climate_envelope") or {}
    balance = envelope.get(key)
    seasons = dict(season_blocks(envelope))
    if not balance:
        for name, season in seasons.items():
            if isinstance(season.get("water"), dict):
                raise ValueError(
                    f"{name} counts its growing period on GAEZ's reference water balance, but "
                    f"the profile has no {key}: add one for its soil, or remove the water."
                )
            if season.get("water"):
                raise ValueError(
                    f"{name} names water type '{season['water']}' but the profile has no "
                    f"{key}: add one, or remove the name."
                )
        return
    if balance.get("method") != "gaez":
        raise ValueError(
            f"{key}: method '{balance.get('method')}' is unknown; the method is 'gaez'."
        )
    soil = balance.get("soil_water_mm")
    if isinstance(soil, bool) or not isinstance(soil, int | float) or not soil > 0:
        raise ValueError(f"{key}: soil_water_mm must be a positive number of mm, got {soil!r}.")
    p = balance.get("depletion_fraction")
    if isinstance(p, bool) or not isinstance(p, int | float) or not 0 < p < 1:
        raise ValueError(f"{key}: depletion_fraction must be between 0 and 1, got {p!r}.")
    types = balance.get("crop_types") or {}
    # A perennial judges water by its growing period (Table 4-1), on the balance's
    # soil: only annual seasons need crop types.
    perennials = {n for n, s in seasons.items() if s.get("method") == "gaez_perennial"}
    if not types and set(seasons) - perennials:
        raise ValueError(f"{key}: give at least one crop type.")
    for name, t in types.items():
        where = f"{key}: crop type '{name}'"
        stages = _numbers(t.get("stages_pct"), 6)
        if stages is None or min(stages) < 0:
            raise ValueError(
                f"{where}: stages_pct must be six lengths in percent of the cycle (D1, D2a, "
                "D2b, D3a, D3b, D4; GAEZ v4 Table A4-2.1)."
            )
        if abs(sum(stages) - 100) > 1e-6:
            raise ValueError(f"{where}: stages_pct must add up to 100, not {sum(stages):g}.")
        kc = _numbers(t.get("kc"), 3)
        if kc is None or min(kc) <= 0:
            raise ValueError(f"{where}: kc must be three positive numbers: Kc1, Kc3, Kc5.")
        ky = _numbers(t.get("ky"), 6)
        if ky is None or min(ky) < 0:
            raise ValueError(
                f"{where}: ky must be six numbers of at least 0, one per stage "
                "(Ky1, Ky2a, Ky2b, Ky3a, Ky3b, Ky4)."
            )
        total = _numbers([t.get("ky_total")], 1)
        if total is None or total[0] < 0:
            raise ValueError(f"{where}: ky_total must be a number of at least 0.")
    if not seasons:
        raise ValueError(f"{key}: the profile has no season for it to judge.")
    for name, season in seasons.items():
        water = season.get("water")
        if name in perennials:
            if not water:
                raise ValueError(
                    f"{name} gives no water (harvest_index, GAEZ v4 Table 4-1), so it would "
                    "not be judged on water."
                )
            continue
        if not water:
            raise ValueError(
                f"{name} names no water type, so it would not be judged on water: "
                f"name one of {', '.join(types)}."
            )
        if water not in types:
            raise ValueError(
                f"{name}: water type '{water}' is not in {key}; it gives {', '.join(types)}."
            )
    cited = profile.get("threshold_sources") or {}
    if not str(cited.get(key) or "").strip() and key not in (profile.get("uncited") or {}):
        raise ValueError(
            f"'{key}' has no citation in threshold_sources and no reason under uncited: "
            "say where the numbers came from, or that nobody knows."
        )


def _check_agro_climatic(profile: dict) -> None:
    """GAEZ v4's agro-climatic constraints (core/envelope/agro_climatic.py): a known
    method and input level, the water balance whose reference soil gives the
    growing period, and a GAEZ crop type (Appendix 5-1) for every season."""
    from groundshift.core.envelope.agro_climatic import INPUT_LEVELS
    from groundshift.core.envelope.water import season_blocks

    key = "agro_climatic_constraints"
    envelope = profile.get("climate_envelope") or {}
    block = envelope.get(key)
    seasons = dict(season_blocks(envelope))
    if not block:
        for name, season in seasons.items():
            if season.get("agro_climatic"):
                raise ValueError(
                    f"{name} names GAEZ crop type '{season['agro_climatic']}' but the profile "
                    f"has no {key}: add them, or remove the name."
                )
        return
    if block.get("method") != "gaez":
        raise ValueError(f"{key}: method '{block.get('method')}' is unknown; the method is 'gaez'.")
    if block.get("input_level") not in INPUT_LEVELS:
        raise ValueError(
            f"{key}: input_level '{block.get('input_level')}' is unknown; use one of "
            f"{', '.join(INPUT_LEVELS)} (GAEZ v4's input levels)."
        )
    if not envelope.get("water_balance"):
        raise ValueError(
            f"{key} count the growing period on GAEZ's reference water balance: the profile "
            "needs a water_balance for its soil."
        )
    if not seasons:
        raise ValueError(f"{key}: the profile has no season for them to judge.")
    for name, season in seasons.items():
        if not str(season.get("agro_climatic") or "").strip():
            raise ValueError(
                f"{name} names no GAEZ crop type (agro_climatic: the crop's name in GAEZ v4 "
                "Appendix 5-1), so its wetness and frost would not be judged."
            )
    cited = profile.get("threshold_sources") or {}
    if not str(cited.get(key) or "").strip() and key not in (profile.get("uncited") or {}):
        raise ValueError(
            f"'{key}' has no citation in threshold_sources and no reason under uncited: "
            "say where the numbers came from, or that nobody knows."
        )


# The thresholds block. Refuse what can't be true; flag what might not be
# (core/envelope/caveats.py).

_ORDER = ("viable_min", "optimal_min", "optimal_max", "viable_max")


def _thresholds(profile: dict) -> dict:
    return (profile.get("climate_envelope") or {}).get("thresholds") or {}


def _check_order(profile: dict) -> None:
    """Each threshold's bounds rise in _ORDER; a count of months has its optimum in 0-12."""
    for variable, bounds in _thresholds(profile).items():
        values = [float(bounds[key]) for key in _ORDER if key in bounds]
        if values != sorted(values):
            raise ValueError(
                f"'{variable}' thresholds are out of order: they must rise "
                "viable_min <= optimal_min <= optimal_max <= viable_max."
            )
        if variable.endswith("_months"):
            # A count of months in a year. Viable ends may reach beyond it,
            # as interpolation between published classes; an optimum may not.
            for key in ("optimal_min", "optimal_max"):
                value = float(bounds.get(key, 0.0))
                if math.isfinite(value) and not 0.0 <= value <= 12.0:
                    raise ValueError(
                        f"'{variable}' {key} is {value:g}: a count of months must be 0 to 12."
                    )


def _check_provenance(profile: dict) -> None:
    """Every threshold says where it came from: a citation, or why there is none."""
    cited = profile.get("threshold_sources") or {}
    uncited = profile.get("uncited") or {}
    for section in ("uncited", "not_scored"):
        for name, reason in (profile.get(section) or {}).items():
            if not str(reason or "").strip():
                raise ValueError(f"{section}: '{name}' needs a reason.")
    for variable in _thresholds(profile):
        if variable in cited and variable in uncited:
            raise ValueError(f"'{variable}' is both cited and uncited; keep one.")
        if not str(cited.get(variable) or "").strip() and variable not in uncited:
            raise ValueError(
                f"'{variable}' has no citation in threshold_sources and no reason "
                "under uncited: say where the numbers came from, or that nobody knows."
            )


def _check_units(profile: dict) -> None:
    """Each threshold's name ends in its unit, and its values are possible in that unit."""
    thresholds = (profile.get("climate_envelope") or {}).get("thresholds") or {}
    for variable, bounds in thresholds.items():
        if not variable.endswith(_UNIT_SUFFIXES):
            raise ValueError(
                f"Threshold variable '{variable}' must end in its unit: "
                f"{', '.join(_UNIT_SUFFIXES)}."
            )
        sides = [(bounds.get("viable_min"), bounds.get("optimal_min"))]
        sides.append((bounds.get("optimal_max"), bounds.get("viable_max")))
        sides = [(float(a), float(b)) for a, b in sides if None not in (a, b)]
        if any(math.isinf(a) != math.isinf(b) for a, b in sides):
            raise ValueError(
                f"'{variable}' leaves a side half open: a side is left open only with both "
                "its limits infinite (viable_min and optimal_min at -.inf, or optimal_max "
                "and viable_max at .inf), or the ramp between them has no score."
            )
        finite = [float(v) for v in bounds.values() if math.isfinite(float(v))]
        if variable.endswith("_c") and any(abs(v) > _MAX_PLAUSIBLE_CELSIUS for v in finite):
            raise ValueError(
                f"'{variable}' has a threshold above {_MAX_PLAUSIBLE_CELSIUS:.0f}: "
                "thresholds must be in degrees Celsius (is it Fahrenheit?)."
            )
        if variable.endswith("_mm") and any(v < 0 for v in finite):
            raise ValueError(f"'{variable}' has a negative threshold: rainfall cannot be < 0 mm.")
        if variable.endswith(("_index", "_fraction")) and any(not 0 <= v <= 1 for v in finite):
            raise ValueError(f"'{variable}' is a ratio: its thresholds run 0 to 1 (a percentage?).")
