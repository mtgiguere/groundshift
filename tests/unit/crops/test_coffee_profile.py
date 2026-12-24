"""The coffee profile is GAEZ v4's arabica: a perennial, scored over the year.

It carried limits from the coffee literature (mean temperature best at 18-21 °C,
Alègre 1959 via DaMatta et al. 2007), FAO Ecocrop, and Sys et al. (1993) for the
coldest month's minimum and the dry months. It now carries GAEZ's arabica, numbers
written from GAEZ's tables (GAEZ v4 Model Documentation and GAEZv4_Appendices.xlsx):
the year's temperature profile and relative humidity (Table A4-3.10), heat units
and thermal climates (Table A4-6.1), the harvest-index adjustment for a short
growing period (Table 4-1), and the agro-climatic constraints (Appendix 5-1).
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from tests.unit.gaez_tables import cycle_names

_PROFILES_DIR = Path(__file__).parents[3] / "crop_profiles"
PROFILE = load_profile_from_yaml(_PROFILES_DIR / "coffee.yaml")
ENVELOPE = PROFILE["climate_envelope"]
[SEASON] = ENVELOPE["gaez_seasons"]


def test_coffee_is_the_only_arabica_profile():
    # A second identical profile made the transition recommender suggest
    # "Arabica Coffee, overlap 1.00" to coffee growers.
    assert not (_PROFILES_DIR / "coffee_arabica.yaml").exists()


def test_coffee_is_gaez_arabica_one_perennial_type():
    assert (SEASON["name"], SEASON["method"]) == ("arabica coffee", "gaez_perennial")


def test_every_number_is_cited():
    assert not PROFILE.get("uncited")
    assert set(ENVELOPE["thresholds"]) == {"annual_precipitation_mm"}


def test_the_years_temperature_profile_and_humidity_are_gaez_table_a4_3_10():
    # "Coffee, arabica": N7-N9 0; N6 0/.167/.167; N5 .333/.5/.5; N2 .333/.5/.667; N1 0;
    # RHmin at least .4/.3/.3 and at most .8/.9/.9 (no RHavg limit, unlike cocoa).
    cold = [f"L{k}{t}" for k in range(7, 10) for t in "ab"]
    assert SEASON["constraints"] == [
        {"days_in": cold, "at_most": [0, 0, 0]},
        {"days_in": ["L6a", "L6b"], "at_most": [0, 0.167, 0.167]},
        {"days_in": ["L5a", "L5b"], "at_most": [0.333, 0.5, 0.5]},
        {"days_in": ["L2a", "L2b"], "at_most": [0.333, 0.5, 0.667]},
        {"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]},
    ]
    assert SEASON["humidity"] == [
        {"variable": "relative_humidity_lowest_month_fraction", "at_least": [0.40, 0.30, 0.30]},
        {"variable": "relative_humidity_lowest_month_fraction", "at_most": [0.80, 0.90, 0.90]},
    ]


def test_frost_is_scored_by_gaezs_cold_classes_not_listed_as_unscored():
    # No day below 5 °C (N7-N9) and GAEZ's frost table: the cold side Sys's
    # coldest-month minimum scored before.
    assert "frost" not in PROFILE["not_scored"]


def test_heat_units_cycle_and_thermal_climates_are_gaez_table_a4_6_1():
    from groundshift.core.envelope.gaez_profile import THERMAL_CLIMATES

    assert SEASON["heat_units"] == [4800, 5500, 8000, 8500]
    assert SEASON["cycle_days"] == 270
    tropics = {"tropical lowland", "tropical highland"}
    assert set(THERMAL_CLIMATES) - set(SEASON["not_in"]) == tropics


def test_water_is_gaez_table_4_1s_harvest_index_for_arabica():
    assert SEASON["water"] == {"harvest_index": [60, 180]}


def test_the_growing_period_is_counted_on_gaezs_reference_balance():
    balance = ENVELOPE["water_balance"]
    assert (balance["soil_water_mm"], balance["depletion_fraction"]) == (100.0, 0.5)
    assert "crop_types" not in balance


def test_arabica_names_its_rows_in_gaez_appendix_5_1():
    assert (SEASON["agro_climatic"], SEASON["frost_cycle_days"]) == ("Coffee arabica", 365)
    assert cycle_names(SEASON) == ("270", "365")


def test_inputs_are_low_by_default():
    assert ENVELOPE["agro_climatic_constraints"] == {"method": "gaez", "input_level": "low"}


def test_annual_rainfall_stays_for_rainfall_limits():
    # Optimum 1200-1800 mm (Alègre 1959 via DaMatta et al. 2007); viable 750-4200 mm
    # (Ecocrop Coffea arabica RMIN, RMAX); scored only with --rainfall annual.
    t = ENVELOPE["thresholds"]["annual_precipitation_mm"]
    limits = (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])
    assert limits == (750.0, 1200.0, 1800.0, 4200.0)


@pytest.mark.parametrize(
    ("key", "words"),
    [
        ("gaez_seasons", ("Table A4-3.10", "Table A4-6.1", "Table 4-1", "over the year")),
        ("water_balance", ("100 mm", "PyAEZ")),
        ("agro_climatic_constraints", ("Appendix 5-1", "CC BY-NC 4.0", "270", "365")),
        ("annual_precipitation_mm", ("DaMatta", "Ecocrop", "Coffea arabica")),
    ],
)
def test_every_part_cites_its_source(key, words):
    citation = PROFILE["threshold_sources"][key]
    for word in words:
        assert word in citation


def test_the_flowering_dry_season_gaez_lacks_is_named_not_scored():
    # Matt's choice (December 2026): GAEZ's rule alone; Sys's classes are shown, not scored.
    reason = PROFILE["not_scored"]["dry season"]
    for text in ("Table 4-1", "Sys", "Grüter", "1-4 months", "twice"):
        assert text in reason


def test_huilas_anchor_is_kept_to_the_cited_coffee_elevations():
    # Without the band the crop map spread Huila's coffee over valley floor and páramo.
    huila = next(a for a in PROFILE["calibration_anchors"] if a["id"] == "colombia_huila")
    assert huila["elevation_m"] == [800, 2000]
    source = " ".join(huila["elevation_source"].split())
    for text in ("García", "PLoS ONE 9(12):e113510", "between 800 and 2000 masl"):
        assert text in source
