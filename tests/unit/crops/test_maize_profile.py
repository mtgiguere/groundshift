"""The maize profile scores growing-season climate, with every threshold cited.

Annual mean temperature cannot represent a crop grown in one warm season: Iowa
(mean annual 8.6 °C, ~24 °C summers) scored 0.00 under the old profile while
FAO GAEZ v5 rates it 0.82. Thresholds now come from FAO Ecocrop.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

PROFILE = load_profile_from_yaml(Path(__file__).parents[3] / "crop_profiles" / "maize.yaml")
THRESHOLDS = PROFILE["climate_envelope"]["thresholds"]


def _trapezoid(variable: str) -> tuple[float, float, float, float]:
    t = THRESHOLDS[variable]
    return (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])


def test_maize_scores_warmest_quarter_temperature_not_annual_mean():
    assert "warmest_quarter_temp_c" in THRESHOLDS
    assert "mean_annual_temp_c" not in THRESHOLDS


def test_warmest_quarter_temperature_matches_ecocrop():
    # Ecocrop Zea mays L. s. mays: TMIN 10, TOPMN 18, TOPMX 33, TMAX 47 (°C).
    assert _trapezoid("warmest_quarter_temp_c") == (10.0, 18.0, 33.0, 47.0)


def test_annual_precipitation_matches_ecocrop():
    # Ecocrop Zea mays L. s. mays: RMIN 400, ROPMN 600, ROPMX 1200, RMAX 1800 (mm/yr).
    assert _trapezoid("annual_precipitation_mm") == (400.0, 600.0, 1200.0, 1800.0)


def test_altitude_is_not_scored():
    # Altitude was an uncited stand-in for temperature. With growing-season
    # temperature scored directly, it would count the same limit twice.
    assert "altitude_m" not in THRESHOLDS


@pytest.mark.parametrize("variable", sorted(THRESHOLDS))
def test_every_threshold_cites_its_source(variable):
    citation = PROFILE["threshold_sources"][variable]
    assert "Ecocrop" in citation
    assert "Zea mays" in citation
