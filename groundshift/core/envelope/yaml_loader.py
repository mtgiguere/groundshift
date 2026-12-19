import math
from pathlib import Path

import yaml

# Threshold variable names end in their unit, so any data source and any
# profile can be checked against each other.
_UNIT_SUFFIXES = ("_c", "_mm", "_m", "_months")

# No crop threshold for air temperature is plausible above this (the hottest
# air temperature ever recorded is about 57 °C). A larger value is almost
# certainly Fahrenheit. A backstop only: Fahrenheit values below 60 (a cold
# crop) cannot be told apart from Celsius, which is why the name's _c matters.
_MAX_PLAUSIBLE_CELSIUS = 60.0


def load_profile_from_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        profile = yaml.safe_load(f)
    _check_units(profile)
    return profile


def _check_units(profile: dict) -> None:
    thresholds = (profile.get("climate_envelope") or {}).get("thresholds") or {}
    for variable, bounds in thresholds.items():
        if not variable.endswith(_UNIT_SUFFIXES):
            raise ValueError(
                f"Threshold variable '{variable}' must end in its unit: "
                f"{', '.join(_UNIT_SUFFIXES)}."
            )
        finite = [float(v) for v in bounds.values() if math.isfinite(float(v))]
        if variable.endswith("_c") and any(abs(v) > _MAX_PLAUSIBLE_CELSIUS for v in finite):
            raise ValueError(
                f"'{variable}' has a threshold above {_MAX_PLAUSIBLE_CELSIUS:.0f}: "
                "thresholds must be in degrees Celsius (is it Fahrenheit?)."
            )
        if variable.endswith("_mm") and any(v < 0 for v in finite):
            raise ValueError(f"'{variable}' has a negative threshold: rainfall cannot be < 0 mm.")
