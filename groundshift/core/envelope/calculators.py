"""Load the calculator settings: how derived climate variables are computed.

One file serves every crop in a run (climate_variables.yaml at the repository
root), so crops are scored on the same definitions. Every setting must be
stated: a missing one is an error, not a silent default. The bioclim variables
are fixed, since they reproduce WorldClim's published layers.

The file also states the run's reference evapotranspiration (et0: its method,
and for Penman-Monteith the wind's measurement height), which dry months, the
crop water balances, the agro-climatic wetness indicator and the snow balance
all use (core/envelope/et0.py).
"""

from functools import partial
from pathlib import Path

import yaml

from groundshift.core.envelope.et0 import Et0Setting
from groundshift.core.envelope.monthly import (
    BIOCLIM,
    Calculator,
    frost_index,
    growing_season_temp,
)
from groundshift.core.envelope.water_balance import dry_months

DEFAULT_SETTINGS_PATH = Path(__file__).parents[3] / "climate_variables.yaml"

# Derived variables with one published definition: not settings.
FIXED: dict[str, Calculator] = {
    "growing_season_temp_c": Calculator(
        growing_season_temp,
        "mean (tmin + tmax) / 2 over April-October north of the equator, October-April "
        "south (Jones 2006, as applied to WorldClim in Jones 2010)",
    ),
    "frost_index": Calculator(
        frost_index,
        "air frost index DDF^0.5 / (DDF^0.5 + DDT^0.5), DDF and DDT the degree-days of the "
        "months at or below and above 0 °C (Nelson and Outcalt 1987), with which GAEZ v4 "
        "classes permafrost: continuous above 0.625, discontinuous above 0.570 (Ch. 3, "
        "Table 3-3)",
        "GAEZ also counts soils with a gelic connotation as permafrost wherever they lie; "
        "soils are not read here",
    ),
}

_ET0_KEY = "et0"


def _settings(path: Path) -> dict:
    # An empty file is an empty mapping; load_calculators then refuses the missing et0.
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_et0(path: Path = DEFAULT_SETTINGS_PATH) -> Et0Setting:
    """The run's ET0 method, as the settings file states it."""
    return Et0Setting.from_options(_settings(path).get(_ET0_KEY), path)


def load_calculators(path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Calculator]:
    """The bioclim calculators plus the derived ones the settings file defines.

    Raises ValueError when the et0 block is missing or invalid, a setting names
    a variable with a fixed definition or one no builder knows, or its options
    are wrong.
    """
    settings = _settings(path)
    # Stated and valid, or nothing runs: dry months and every water balance read it.
    Et0Setting.from_options(settings.pop(_ET0_KEY, None), path)
    calculators = {**BIOCLIM, **FIXED}
    for name, options in settings.items():
        if name in calculators:
            raise ValueError(
                f"{path}: '{name}' has a fixed published definition and is not a setting."
            )
        if name not in _BUILDERS:
            raise ValueError(f"{path}: unknown variable '{name}'; known: {sorted(_BUILDERS)}")
        calculators[name] = _BUILDERS[name](options or {}, path)
    return calculators


def _dry_months(options: dict, path: Path) -> Calculator:
    """dry_months from its settings block: a positive fraction of ET0, nothing else."""
    if "et0" in options:
        raise ValueError(
            f"{path}: dry_months no longer chooses its own ET0: the run's et0 block does, "
            "for everything that uses ET0 (et0: method: penman_monteith or hargreaves)"
        )
    unknown = sorted(set(options) - {"fraction"})
    if unknown:
        raise ValueError(f"{path}: dry_months does not take {', '.join(unknown)}")
    fraction = options.get("fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, int | float) or fraction <= 0:
        raise ValueError(f"{path}: dry_months.fraction must be a positive number, got {fraction!r}")
    threshold = f"rainfall below {fraction} × ET0"
    if fraction == 0.5:
        threshold += " (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73)"
    # The run's ET0 is named once with the climate (its source's provenance), and its
    # caveat said once for every profile that reads it (caveats.py).
    return Calculator(partial(dry_months, fraction=fraction), f"months with {threshold}")


# The derived variables a settings file may define, each built from its options.
_BUILDERS = {"dry_months": _dry_months}
