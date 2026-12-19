"""The tea profile: literature temperature bands, a cited heat limit, Ecocrop elsewhere.

FAO Ecocrop's tea optimum (20–30 °C) is so broad that warming barely
registers: East Africa would lose none of today's tea area by 2100 under
SSP5-8.5. The tea literature says tea grows well at 18–25 °C and that air
temperatures above 30 °C reduce shoot growth (De Costa et al. 2007, citing
Carr 1972). Those are air temperatures, so the 30 °C limit is scored against
the warmest month's maximum (WorldClim bio 5), where the heat actually
occurs, rather than against an annual mean that averages it away.
"""

import math
from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

PROFILE = load_profile_from_yaml(Path(__file__).parents[3] / "crop_profiles" / "tea.yaml")
THRESHOLDS = PROFILE["climate_envelope"]["thresholds"]


def _trapezoid(variable: str) -> tuple[float, float, float, float]:
    t = THRESHOLDS[variable]
    return (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])


def test_tea_scores_temperature_heat_and_rainfall_not_altitude():
    assert set(THRESHOLDS) == {
        "mean_annual_temp_c",
        "warmest_month_max_temp_c",
        "annual_precipitation_mm",
    }


def test_temperature_optimum_from_literature_viable_limits_from_ecocrop():
    # Optimum 18–25 °C (De Costa et al. 2007); viable 8–35 °C (Ecocrop TMIN, TMAX).
    assert _trapezoid("mean_annual_temp_c") == (8.0, 18.0, 25.0, 35.0)


def test_heat_limit_is_one_sided_from_carr():
    # Shoot growth falls above 30 °C; Carr (1972) puts the ceiling at 35–40 °C,
    # of which the lower end is taken. No lower limit: cool summers are judged
    # by mean annual temperature.
    assert _trapezoid("warmest_month_max_temp_c") == (-math.inf, -math.inf, 30.0, 35.0)


def test_precipitation_from_ecocrop():
    # Ecocrop Camellia sinensis: RMIN 1000, ROPMN 1400, ROPMX 2000, RMAX 4500 mm.
    assert _trapezoid("annual_precipitation_mm") == (1000.0, 1400.0, 2000.0, 4500.0)


_EXPECTED_SOURCES = {
    "mean_annual_temp_c": ["De Costa", "Ecocrop", "Camellia sinensis"],
    "warmest_month_max_temp_c": ["De Costa", "Carr (1972)"],
    "annual_precipitation_mm": ["Ecocrop", "Camellia sinensis"],
}


def test_every_threshold_has_a_citation():
    assert set(PROFILE["threshold_sources"]) == set(THRESHOLDS)


@pytest.mark.parametrize(("variable", "sources"), sorted(_EXPECTED_SOURCES.items()))
def test_each_threshold_cites_the_sources_its_numbers_come_from(variable, sources):
    citation = PROFILE["threshold_sources"][variable]
    for source in sources:
        assert source in citation


def test_drought_plugin_uses_the_same_rainfall_floor_as_the_envelope():
    precip = THRESHOLDS["annual_precipitation_mm"]
    assert PROFILE["precip_viable_min_mm"] == precip["viable_min"]
    assert PROFILE["precip_optimal_min_mm"] == precip["optimal_min"]
