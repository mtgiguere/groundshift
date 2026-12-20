"""Flag what might not be true: caveats printed with every result.

The profile loader refuses what can't be true (yaml_loader.py). What might
not be true runs, but is said in the output: thresholds nobody has published,
limits a crop has that are not scored, optimums no land on Earth has, and
known weaknesses of the methods behind the variables scored.
"""

import math

from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.gaez_profile import ProfileSeason
from groundshift.core.envelope.monthly import Calculator
from groundshift.core.envelope.winter import WinterSeason

# The range each variable takes on land, 60°S to 84°N, in WorldClim 2.1's
# 1970-2000 normals at 10′ (checked by an integration test). An optimum
# beyond it describes a climate no land has: possible in a typo, unusual in a crop.
OBSERVED_RANGES: dict[str, tuple[float, float]] = {
    "mean_annual_temp_c": (-27.2, 31.0),
    "warmest_month_max_temp_c": (-9.0, 48.1),
    "warmest_quarter_temp_c": (-13.1, 38.2),
    "annual_precipitation_mm": (0.0, 11191.0),
    "altitude_m": (-352.0, 6251.0),
    "dry_months": (0.0, 12.0),
    "growing_season_temp_c": (-20.2, 35.2),
    "coldest_month_min_temp_c": (-49.7, 26.3),
}


def profile_caveats(profile: dict, calculators: dict[str, Calculator]) -> list[str]:
    """Plain-language caveats for one profile scored with these calculators."""
    thresholds = (profile.get("climate_envelope") or {}).get("thresholds") or {}
    by_reason: dict[str, list[str]] = {}
    for variable, reason in (profile.get("uncited") or {}).items():
        by_reason.setdefault(str(reason), []).append(variable)
    caveats = [
        f"{', '.join(variables)}: no cited source for these limits ({reason})"
        for reason, variables in by_reason.items()
    ]
    caveats += [
        f"{limit}: not scored ({reason})"
        for limit, reason in (profile.get("not_scored") or {}).items()
    ]
    for variable, bounds in thresholds.items():
        unusual = _unusual_optimum(variable, bounds)
        if unusual:
            caveats.append(unusual)
    for variable in thresholds:
        calculator = calculators.get(variable)
        if calculator is not None and calculator.caveat:
            caveats.append(f"{variable}: {calculator.caveat}")
    season = (profile.get("climate_envelope") or {}).get("growing_season")
    if season:
        caveat = EcocropSeason.from_profile(season).calculator().caveat
        if caveat:
            caveats.append(f"growing season: {caveat}")
    winter = (profile.get("climate_envelope") or {}).get("winter_season")
    if winter:
        caveats.append(f"winter season: {WinterSeason.from_profile(winter).calculator().caveat}")
    subtropical = (profile.get("climate_envelope") or {}).get("subtropical_season")
    if subtropical:
        season = ProfileSeason.from_profile(subtropical)
        caveats.append(f"{season.name}: {season.calculator().caveat}")
    return caveats


def _unusual_optimum(variable: str, bounds: dict) -> str | None:
    if variable not in OBSERVED_RANGES:
        return None
    low, high = OBSERVED_RANGES[variable]
    optimum = [float(bounds[k]) for k in ("optimal_min", "optimal_max") if k in bounds]
    finite = [v for v in optimum if math.isfinite(v)]
    if all(low <= v <= high for v in finite):
        return None
    lo, hi = optimum
    return (
        f"{variable}: optimum {lo:g} to {hi:g} reaches beyond the {low:g} to {high:g} "
        "found on land (WorldClim 1970-2000); check the value"
    )
