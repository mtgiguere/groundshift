"""The engine on real climate, offline (CRU TS 4.10 clips; see conftest.py).

Expectations are what must hold at any resolution: a crop region is suitable
(above 0.5), a place the crop cannot grow is not (below 0.05). A known gap is
pinned as a strict xfail, so fixing it turns CI red until its declaration in
the profile is updated; none is open today.
"""

import pytest

_CROP_REGIONS = [
    ("wheat", "beauce"),
    ("wheat", "pampas"),  # southern hemisphere
    ("wheat", "arsi"),  # tropical highlands
    ("wine_grape", "mosel"),
    ("wine_grape", "bordeaux"),
    ("maize", "iowa"),
    ("coffee", "huila"),
    ("cacao", "cote_divoire_southwest"),
    ("cacao", "ghana_ashanti"),
]

# Maize grows in the humid lowlands: GAEZ v5 rates the Congo box 0.61 (climate only,
# low inputs, rain-fed) and Monfreda et al. (2008) map maize in both boxes (Congo 2.9
# kha, Amazon 1.8 kha). GAEZ v5 rates the western Amazon 0, by a rule its documented
# tables do not give (ARCHITECTURE.md, "agro-climatic constraints").
_CANNOT_GROW = (
    [
        (crop, place)
        for crop in ("wheat", "wine_grape")
        for place in ("amazon", "sahara", "congo", "siberia")
    ]
    + [("maize", place) for place in ("sahara", "siberia")]
    + [(crop, place) for crop in ("coffee", "tea") for place in ("sahara", "siberia")]
    + [("cacao", place) for place in ("sahara", "siberia", "iowa")]
)


@pytest.mark.parametrize(("crop", "place"), _CROP_REGIONS)
def test_crop_regions_are_suitable(score, crop, place):
    assert score(crop, place) > 0.5


@pytest.mark.parametrize(("crop", "place"), _CANNOT_GROW)
def test_places_a_crop_cannot_grow_are_not(score, crop, place):
    assert score(crop, place) < 0.05


def test_cocoa_is_kept_out_of_the_tropical_highlands(score):
    # GAEZ v4 Table A4-6.1 grows neither cocoa type in the tropical highland; the
    # Sidama box lies 1100-2800 m up.
    assert score("cacao", "sidama") == 0.0


def test_the_fixtures_vapour_pressure_is_in_kpa_as_worldclims_is():
    # CRU gives hPa; a factor of ten would saturate every cell (relative humidity
    # clipped to 1, above cocoa's 0.9 limit). West Africa's cocoa belt is humid,
    # within GAEZ's optimum for cocoa (0.70-0.85 annual mean).
    import numpy as np

    from tests.unit.science.conftest import CruHumidityFixture

    for place in ("cote_divoire_southwest", "ghana_ashanti"):
        rh = CruHumidityFixture(place).fetch("relative_humidity_fraction", None, None)
        assert 0.70 <= float(np.nanmean(rh)) <= 0.85


def test_irrigated_punjab_wheat_is_suitable_once_water_is_set_aside(score):
    assert score("wheat", "punjab", water="irrigated") > 0.6
    assert score("wheat", "punjab") < score("wheat", "punjab", water="irrigated")


def test_irrigation_does_not_fix_heat(score):
    # Saharan winters suit irrigated wheat; its summers are too hot for grapes
    # with any amount of water.
    assert score("wheat", "sahara", water="irrigated") > 0.5
    assert score("wine_grape", "sahara", water="irrigated") < 0.05


def test_kansas_winter_wheat_country_suits_wheat(score):
    # Kansas's summers are too hot for a spring season; its winter wheat passes
    # GAEZ v4's dormancy, cold-kill and vernalization test.
    assert score("wheat", "kansas") > 0.5


@pytest.mark.parametrize("place", ["bordeaux", "pampas"])
def test_coffee_is_unsuitable_where_winters_bring_frost(score, place):
    assert score("coffee", place) < 0.05


def test_subtropical_wheat_keeps_to_gaez_thermal_climates(subtropical):
    # GAEZ v4 Table A4-6.1: allowed in the tropical highland (Arsi, 1800-2800 m),
    # not the tropical lowland: Central America's Pacific coast scores 0.13 on
    # temperature alone, 0 with the rule (Table 3-1, altitude from ETOPO1).
    assert subtropical("wheat", "arsi") > 0.9
    assert subtropical("wheat", "central_america_pacific") == 0.0
