"""The cacao profile is GAEZ v4's cocoa: two perennial types, scored over the year.

The first profile carried thresholds with no recorded source (mean temperature
18-34 °C, rainfall 1250-3000 mm, altitude below 900 m). It now carries GAEZ's
common and hybrid cocoa, numbers written from GAEZ's tables (GAEZ v4 Model
Documentation and GAEZv4_Appendices.xlsx): the year's temperature profile and
relative humidity (Table A4-3.10), heat units and thermal climates (Table
A4-6.1), the harvest-index adjustment for a short growing period (Table 4-1),
and the agro-climatic constraints (Appendix 5-1).
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from tests.unit.gaez_tables import cycle_names

PROFILE = load_profile_from_yaml(Path(__file__).parents[3] / "crop_profiles" / "cacao.yaml")
ENVELOPE = PROFILE["climate_envelope"]
SEASONS = {season["name"]: season for season in ENVELOPE["gaez_seasons"]}
_COMUN, _HYBRID = "cocoa (comun)", "cocoa (hybrid)"
_COLD = [f"L{k}{t}" for k in range(5, 10) for t in "ab"]


def test_cacao_is_gaez_two_perennial_cocoa_types():
    assert list(SEASONS) == [_COMUN, _HYBRID]
    assert {s["method"] for s in SEASONS.values()} == {"gaez_perennial"}


def test_every_number_is_cited():
    assert not PROFILE.get("uncited")
    assert set(ENVELOPE["thresholds"]) == {"annual_precipitation_mm"}


@pytest.mark.parametrize("name", [_COMUN, _HYBRID])
def test_the_years_temperature_profile_and_humidity_are_gaez_table_a4_3_10(name):
    season = SEASONS[name]
    assert season["constraints"] == [
        {"days_in": _COLD, "at_most": [0, 0, 0]},
        {"days_in": ["L4a", "L4b"], "at_most": [0, 0.167, 0.167]},
        {"days_in": ["L1a", "L1b"], "at_most": [0.167, 0.5, 0.667]},
    ]
    assert season["humidity"] == [
        {"variable": "relative_humidity_fraction", "at_least": [0.70, 0.60, 0.60]},
        {"variable": "relative_humidity_fraction", "at_most": [0.85, 0.90, 0.90]},
        {"variable": "relative_humidity_lowest_month_fraction", "at_least": [0.50, 0.45, 0.40]},
        {"variable": "relative_humidity_lowest_month_fraction", "at_most": [0.80, 0.85, 0.85]},
    ]


@pytest.mark.parametrize("name", [_COMUN, _HYBRID])
def test_heat_units_and_thermal_climates_are_gaez_table_a4_6_1(name):
    from groundshift.core.envelope.gaez_profile import THERMAL_CLIMATES

    season = SEASONS[name]
    assert season["heat_units"] == [7750, 8500, 9750, 10950]
    assert set(THERMAL_CLIMATES) - set(season["not_in"]) == {"tropical lowland", "subtropics"}


@pytest.mark.parametrize("name", [_COMUN, _HYBRID])
def test_water_is_gaez_table_4_1s_harvest_index_for_cocoa(name):
    assert SEASONS[name]["water"] == {"harvest_index": [90, 180]}


def test_the_growing_period_is_counted_on_gaezs_reference_balance():
    balance = ENVELOPE["water_balance"]
    assert (balance["soil_water_mm"], balance["depletion_fraction"]) == (100.0, 0.5)
    assert "crop_types" not in balance


def test_each_type_names_its_rows_in_gaez_appendix_5_1():
    assert {n: (s["agro_climatic"], s["frost_cycle_days"]) for n, s in SEASONS.items()} == {
        _COMUN: ("Cocoa (comun)", 365),
        _HYBRID: ("Cocoa (hybrid)", 365),
    }
    assert cycle_names(SEASONS[_COMUN]) == ("300", "365")
    assert cycle_names(SEASONS[_HYBRID]) == ("330", "365")


def test_inputs_are_low_by_default():
    assert ENVELOPE["agro_climatic_constraints"] == {"method": "gaez", "input_level": "low"}


def test_annual_rainfall_stays_for_rainfall_limits():
    # Ecocrop Theobroma cacao L.: RMIN 900, ROPMN 1200, ROPMX 3000, RMAX 7600 (mm/yr),
    # scored only with --rainfall annual.
    t = ENVELOPE["thresholds"]["annual_precipitation_mm"]
    limits = (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])
    assert limits == (900.0, 1200.0, 3000.0, 7600.0)


@pytest.mark.parametrize(
    ("key", "words"),
    [
        ("gaez_seasons", ("Table A4-3.10", "Table A4-6.1", "Table 4-1", "over the year")),
        ("water_balance", ("100 mm", "PyAEZ")),
        ("agro_climatic_constraints", ("Appendix 5-1", "CC BY-NC 4.0", "365")),
        ("annual_precipitation_mm", ("Ecocrop", "Theobroma cacao")),
    ],
)
def test_every_part_cites_its_source(key, words):
    citation = PROFILE["threshold_sources"][key]
    for word in words:
        assert word in citation


def test_the_dry_season_rule_gaez_v5_does_not_publish_is_named_not_copied():
    reason = PROFILE["not_scored"]["dry season"]
    for text in ("Table 4-1", "GAEZ v5", "not copied", "Schroth", "3.7"):
        assert text in reason
