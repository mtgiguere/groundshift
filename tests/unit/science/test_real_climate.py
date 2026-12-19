"""The engine on real climate, offline (CRU TS 4.10 clips; see conftest.py).

Expectations are what must hold at any resolution: a crop region is suitable
(above 0.5), a place the crop cannot grow is not (below 0.05). Known gaps are
pinned as strict xfails, so fixing one turns CI red until its declaration in
the profile is updated.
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
]

_CANNOT_GROW = [
    (crop, place)
    for crop in ("wheat", "wine_grape", "maize")
    for place in ("amazon", "sahara", "congo", "siberia")
] + [(crop, place) for crop in ("coffee", "tea") for place in ("sahara", "siberia")]


@pytest.mark.parametrize(("crop", "place"), _CROP_REGIONS)
def test_crop_regions_are_suitable(score, crop, place):
    assert score(crop, place) > 0.5


@pytest.mark.parametrize(("crop", "place"), _CANNOT_GROW)
def test_places_a_crop_cannot_grow_are_not(score, crop, place):
    assert score(crop, place) < 0.05


def test_irrigated_punjab_wheat_is_suitable_once_water_is_set_aside(score):
    assert score("wheat", "punjab", water="irrigated") > 0.6
    assert score("wheat", "punjab") < score("wheat", "punjab", water="irrigated")


def test_irrigation_does_not_fix_heat(score):
    # Saharan winters suit irrigated wheat; its summers are too hot for grapes
    # with any amount of water.
    assert score("wheat", "sahara", water="irrigated") > 0.5
    assert score("wine_grape", "sahara", water="irrigated") < 0.05


def test_winter_wheat_country_scores_low_as_the_wheat_profile_declares(score):
    assert score("wheat", "kansas") < 0.5


@pytest.mark.xfail(
    strict=True,
    reason="coffee does not score frost (declared under not_scored in coffee.yaml)",
)
@pytest.mark.parametrize("place", ["bordeaux", "pampas"])
def test_coffee_is_unsuitable_where_winters_bring_frost(score, place):
    assert score("coffee", place) < 0.05
