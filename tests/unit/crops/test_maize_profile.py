"""The maize profile is GAEZ v4's maize: three crop types, each in its own climates.

Annual mean temperature could not represent a crop grown in one warm season
(Iowa scored 0.00 while FAO GAEZ v5 rates it 0.82), and Ecocrop's 1800 mm
rainfall ceiling scored humid Central America 0.16 against GAEZ v5's 0.61. The
profile now carries GAEZ's maize types with their own temperature profiles,
heat units, crop water balance and agro-climatic constraints, numbers written
from GAEZ's tables (GAEZ v4 Model Documentation and GAEZv4_Appendices.xlsx).
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from tests.unit.gaez_tables import cycle_names

PROFILE = load_profile_from_yaml(Path(__file__).parents[3] / "crop_profiles" / "maize.yaml")
ENVELOPE = PROFILE["climate_envelope"]
SEASONS = {season["name"]: season for season in ENVELOPE["gaez_seasons"]}

_LOWLAND = "tropical lowland maize"
_HIGHLAND_SHORT = "tropical highland maize, 120-150 days"
_HIGHLAND_LONG = "tropical highland maize, 180-300 days"
_TEMPERATE = "temperate and subtropical maize"


def _heat(name):
    return {c["days"]: c["heat_units"] for c in SEASONS[name]["cycles"]}


def test_maize_is_gaez_three_crop_types_the_highland_one_split_by_its_climates():
    assert list(SEASONS) == [_LOWLAND, _HIGHLAND_SHORT, _HIGHLAND_LONG, _TEMPERATE]
    assert "growing_season" not in ENVELOPE and "winter_season" not in ENVELOPE


def test_ecocrop_temperature_is_no_longer_scored():
    # The types' temperature profiles and heat units replace it.
    assert "warmest_quarter_temp_c" not in ENVELOPE["thresholds"]


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        # GAEZ v4 Table A4-6.1: the thermal climates each type is grown in.
        (_LOWLAND, {"tropical lowland", "subtropics"}),
        (_HIGHLAND_SHORT, {"tropical lowland", "tropical highland"}),
        (_HIGHLAND_LONG, {"tropical highland"}),
        (_TEMPERATE, {"subtropics", "temperate"}),
    ],
)
def test_each_type_is_kept_to_its_thermal_climates(name, allowed):
    from groundshift.core.envelope.gaez_profile import THERMAL_CLIMATES

    assert set(THERMAL_CLIMATES) - set(SEASONS[name]["not_in"]) == allowed


def test_cycles_and_heat_units_are_gaez_table_a4_6_1():
    assert _heat(_LOWLAND) == {
        90: [2100, 2300, 3150, 3600],
        105: [2250, 2450, 3675, 4200],
        120: [2400, 2600, 4200, 4800],
        135: [2550, 2750, 4725, 5400],
    }
    assert {**_heat(_HIGHLAND_SHORT), **_heat(_HIGHLAND_LONG)} == {
        120: [2000, 2100, 3600, 4200],
        150: [2250, 2400, 3750, 4350],
        180: [2500, 2700, 3900, 4500],
        210: [2750, 3000, 4050, 4650],
        240: [3000, 3300, 4200, 4800],
        270: [3250, 3600, 4350, 4950],
        300: [3500, 3900, 4500, 5100],
    }
    assert _heat(_TEMPERATE) == {
        90: [1750, 1800, 2700, 3150],
        105: [1875, 1950, 3150, 3675],
        120: [2000, 2100, 3600, 4200],
        135: [2125, 2250, 4050, 4725],
        150: [2250, 2400, 4500, 5250],
        165: [2375, 2550, 4950, 5775],
        180: [2500, 2700, 5400, 6300],
    }


def _constraints(name):
    return [(c["days_in"], c["at_most"]) for c in SEASONS[name]["constraints"]]


def test_temperature_profiles_are_gaez_table_a4_3_3():
    assert _constraints(_LOWLAND) == [
        (["L6a", "L6b"], [0, 0, 0]),
        (["L5a", "L5b"], [0, 0, 0]),
        (["L4a", "L4b"], [0, 0.167, 0.167]),
    ]
    highland = [
        (["L6a", "L6b"], [0, 0, 0]),
        (["L5a", "L5b"], [0.5, 0.5, 0.5]),
        (["L3a", "L3b"], [0.333, 0.333, 0.333]),
        (["L2a", "L2b"], [0, 0, 0]),
        (["L1a", "L1b"], [0, 0, 0]),
    ]
    assert _constraints(_HIGHLAND_SHORT) == highland
    assert _constraints(_HIGHLAND_LONG) == highland
    assert _constraints(_TEMPERATE) == [
        (["L6a", "L6b"], [0, 0, 0]),
        (["L5a", "L5b"], [0.2, 0.25, 0.25]),
    ]


def test_no_maize_day_falls_below_its_emergence_minimum():
    # GAEZ's emergence minimum (Table A4-6.1: 15 °C lowland, 10 °C the others) and
    # the cycle within LGPt5 follow from the profiles: no day in L6 (5-10 °C), and
    # for lowland maize none in L5 (10-15 °C) either.
    for name in SEASONS:
        assert (["L6a", "L6b"], [0, 0, 0]) in _constraints(name)
    assert (["L5a", "L5b"], [0, 0, 0]) in _constraints(_LOWLAND)


def test_water_types_are_gaez_table_a4_2_1():
    types = ENVELOPE["water_balance"]["crop_types"]
    assert types["tropical maize"]["stages_pct"] == [15, 30, 0, 13, 27, 15]
    assert types["other maize"]["stages_pct"] == [20, 30, 0, 12, 23, 15]
    for t in types.values():
        assert t["kc"] == [0.30, 1.20, 0.35]
        assert t["ky"] == [0.40, 0.40, 0.40, 1.50, 0.50, 0.20]
        assert t["ky_total"] == 1.25
    assert {s["name"]: s["water"] for s in SEASONS.values()} == {
        _LOWLAND: "tropical maize",
        _HIGHLAND_SHORT: "tropical maize",
        _HIGHLAND_LONG: "tropical maize",
        _TEMPERATE: "other maize",
    }


def test_each_type_names_its_rows_in_gaez_appendix_5_1():
    assert {s["name"]: s["agro_climatic"] for s in SEASONS.values()} == {
        _LOWLAND: "Maize (tropical lowland cultivars)",
        _HIGHLAND_SHORT: "Maize (tropical highland cultivars)",
        _HIGHLAND_LONG: "Maize (tropical highland cultivars)",
        _TEMPERATE: "Maize (temperate and subtropical cultivars)",
    }
    assert cycle_names(SEASONS[_HIGHLAND_LONG]) == ("180", "210", "240", "270", "300")


def test_inputs_are_low_by_default():
    assert ENVELOPE["agro_climatic_constraints"] == {"method": "gaez", "input_level": "low"}


def test_annual_rainfall_stays_for_rainfall_limits():
    # Ecocrop Zea mays L. s. mays: RMIN 400, ROPMN 600, ROPMX 1200, RMAX 1800 (mm/yr),
    # scored only with --rainfall annual.
    t = ENVELOPE["thresholds"]["annual_precipitation_mm"]
    limits = (t["viable_min"], t["optimal_min"], t["optimal_max"], t["viable_max"])
    assert limits == (400.0, 600.0, 1200.0, 1800.0)


def test_altitude_is_not_scored():
    # Altitude places the thermal climates; it is not a limit of its own.
    assert "altitude_m" not in ENVELOPE["thresholds"]


@pytest.mark.parametrize(
    ("key", "words"),
    [
        ("gaez_seasons", ("Table A4-6.1", "Table A4-3.3")),
        ("water_balance", ("Table A4-2.1", "FAO-56")),
        ("agro_climatic_constraints", ("Appendix 5-1", "CC BY-NC 4.0")),
        ("annual_precipitation_mm", ("Ecocrop", "Zea mays")),
    ],
)
def test_every_part_cites_its_source(key, words):
    citation = PROFILE["threshold_sources"][key]
    for word in words:
        assert word in citation
