"""Load the calculator settings: how derived climate variables are computed.

One file serves every crop in a run (climate_variables.yaml at the repository
root), so crops are scored on the same definitions. Every setting must be
stated: a missing one is an error, not a silent default. The bioclim variables
are fixed, since they reproduce WorldClim's published layers.
"""

from functools import partial
from pathlib import Path

import yaml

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

_ET0_METHODS = {
    "hargreaves": "ET0 by Hargreaves (FAO-56 Eq. 52)",
}
_ET0_CAVEATS = {
    # The figures are measured by scripts/check_et0.py and rerun by
    # tests/integration/test_et0_check_real_data.py, which fails if they drift.
    "hargreaves": (
        "evaporation estimated from temperature only (Hargreaves), which FAO-56 says "
        "tends to run high in humid climates and low in windy ones. Checked against "
        "FAO-56 Penman-Monteith on WorldClim 1970-2000 (python -m scripts.check_et0), "
        "it ran 35-37% high in Colombia, 2-9% low in Ethiopia and 3-5% high in Central "
        "America, and the dry-month count differed in 15-24% of cells, by under 0.3 "
        "months on average"
    ),
}


def load_calculators(path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Calculator]:
    """The bioclim calculators plus the derived ones the settings file defines."""
    with open(path, encoding="utf-8") as f:
        settings = yaml.safe_load(f) or {}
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
    et0 = options.get("et0")
    if et0 not in _ET0_METHODS:
        known = sorted(_ET0_METHODS)
        raise ValueError(f"{path}: dry_months.et0 must be one of {known}, got {et0!r}")
    fraction = options.get("fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, int | float) or fraction <= 0:
        raise ValueError(f"{path}: dry_months.fraction must be a positive number, got {fraction!r}")
    threshold = f"rainfall below {fraction} × ET0"
    if fraction == 0.5:
        threshold += " (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73)"
    return Calculator(
        partial(dry_months, fraction=fraction),
        f"months with {threshold}; {_ET0_METHODS[et0]}, "
        "extraterrestrial radiation on the 15th of each month (FAO-56 Eqs. 21-25)",
        _ET0_CAVEATS[et0],
    )


_BUILDERS = {"dry_months": _dry_months}
