"""The arabica coffee profile: literature optimum bands, Ecocrop viable limits.

FAO Ecocrop's Coffea arabica entry has an optimum of 14–28 °C, so broad that
warming barely registers: Ethiopia would lose ~1% of today's coffee area by
2100 under SSP5-8.5. The crop-specific literature puts the optimum at 18–21 °C
(Alègre 1959, as cited by DaMatta et al. 2007), with quality loss above 23 °C.
Optimum bands come from that literature; viable limits, which it does not
give, from Ecocrop.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

_PROFILES_DIR = Path(__file__).parents[3] / "crop_profiles"
PROFILE = load_profile_from_yaml(_PROFILES_DIR / "coffee.yaml")
THRESHOLDS = PROFILE["climate_envelope"]["thresholds"]


def _trapezoid(variable: str) -> tuple[float, float, float, float]:
    t = THRESHOLDS[variable]
    return (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])


def test_coffee_is_the_only_arabica_profile():
    # A second identical profile made the transition recommender suggest
    # "Arabica Coffee, overlap 1.00" to coffee growers.
    assert not (_PROFILES_DIR / "coffee_arabica.yaml").exists()


def test_coffee_scores_annual_temperature_and_precipitation_only():
    # Arabica is a perennial of low-seasonality highlands: annual means fit.
    # Altitude was an uncited stand-in for temperature; scoring both would
    # count the same limit twice.
    assert set(THRESHOLDS) == {"mean_annual_temp_c", "annual_precipitation_mm"}


def test_temperature_optimum_from_literature_viable_limits_from_ecocrop():
    # Optimum 18–21 °C (Alègre 1959 via DaMatta et al. 2007);
    # viable 10–34 °C (Ecocrop Coffea arabica TMIN, TMAX).
    assert _trapezoid("mean_annual_temp_c") == (10.0, 18.0, 21.0, 34.0)


def test_precipitation_optimum_from_literature_viable_limits_from_ecocrop():
    # Optimum 1200–1800 mm (Alègre 1959 via DaMatta et al. 2007);
    # viable 750–4200 mm (Ecocrop Coffea arabica RMIN, RMAX).
    assert _trapezoid("annual_precipitation_mm") == (750.0, 1200.0, 1800.0, 4200.0)


@pytest.mark.parametrize("variable", sorted(THRESHOLDS))
def test_every_threshold_cites_both_its_sources(variable):
    citation = PROFILE["threshold_sources"][variable]
    assert "DaMatta" in citation
    assert "Ecocrop" in citation
    assert "Coffea arabica" in citation


def test_drought_plugin_uses_the_same_rainfall_floor_as_the_envelope():
    precip = THRESHOLDS["annual_precipitation_mm"]
    assert PROFILE["precip_viable_min_mm"] == precip["viable_min"]
    assert PROFILE["precip_optimal_min_mm"] == precip["optimal_min"]
