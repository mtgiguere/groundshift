"""Every shipped profile says where each threshold came from, or that nobody knows.

Unrevised profiles were written without a recorded source; they run, but
every output says so. Limits a crop is known to have but that are not scored
are listed with the reason, so a missing number is never mistaken for a
checked one.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

_PROFILES_DIR = Path(__file__).parents[3] / "crop_profiles"
_UNREVISED = ["cacao"]


@pytest.mark.parametrize("path", sorted(_PROFILES_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_profile_loads(path):
    assert load_profile_from_yaml(path)["crop_id"] == path.stem


@pytest.mark.parametrize("crop", _UNREVISED)
def test_unrevised_profiles_declare_every_threshold_uncited(crop):
    profile = load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml")
    thresholds = profile["climate_envelope"]["thresholds"]
    assert set(profile["uncited"]) == set(thresholds)
    assert not profile.get("threshold_sources")


def test_cacao_says_its_dry_season_is_not_scored_and_why():
    profile = load_profile_from_yaml(_PROFILES_DIR / "cacao.yaml")
    reason = profile["not_scored"]["dry season"]
    for text in ("Schroth", "100 mm", "3.7"):
        assert text in reason


def _thresholds(crop):
    return load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml")["climate_envelope"]["thresholds"]


def _bounds(t):
    return [t[k] for k in ("viable_min", "optimal_min", "optimal_max", "viable_max")]


def test_wine_grape_scores_jones_growing_season_temperature():
    # Jones (2010): 13-21 °C for quality wine, 12 °C general cool bound,
    # up to 24 °C for fortified wine, table grapes and raisins.
    profile = load_profile_from_yaml(_PROFILES_DIR / "wine_grape.yaml")
    assert _bounds(profile["climate_envelope"]["thresholds"]["growing_season_temp_c"]) == [
        12.0,
        13.0,
        21.0,
        24.0,
    ]
    assert "Jones" in profile["threshold_sources"]["growing_season_temp_c"]
    assert "altitude_m" not in profile["climate_envelope"]["thresholds"]


def test_wine_grape_rainfall_is_ecocrop_and_says_irrigation_is_not_modelled():
    profile = load_profile_from_yaml(_PROFILES_DIR / "wine_grape.yaml")
    rain = profile["climate_envelope"]["thresholds"]["annual_precipitation_mm"]
    assert _bounds(rain) == [400.0, 700.0, 850.0, 1200.0]
    source = profile["threshold_sources"]["annual_precipitation_mm"]
    assert "Ecocrop" in source and "irrigat" in source
    assert not profile.get("uncited")


def test_olive_rainfall_is_ecocrop_and_its_temperature_stays_uncited():
    profile = load_profile_from_yaml(_PROFILES_DIR / "olive.yaml")
    rain = profile["climate_envelope"]["thresholds"]["annual_precipitation_mm"]
    assert _bounds(rain) == [200.0, 400.0, 700.0, 1200.0]
    assert "Ecocrop" in profile["threshold_sources"]["annual_precipitation_mm"]
    assert set(profile["uncited"]) == {"mean_annual_temp_c", "altitude_m"}
    assert "winter chilling" in profile["not_scored"]


def test_wheat_is_gaezs_four_wheat_types_with_ecocrops_annual_rainfall_kept():
    profile = load_profile_from_yaml(_PROFILES_DIR / "wheat.yaml")
    envelope = profile["climate_envelope"]
    # GAEZ's spring wheat replaced Ecocrop's season, which had no heat-unit limit.
    assert "growing_season" not in envelope
    assert envelope["winter_season"]["method"] == "gaez_winter"
    types = {block["name"]: block for block in envelope["gaez_seasons"]}
    assert list(types) == [
        "sub-tropical wheat",
        "spring wheat",
        "tropical highland wheat, 100-145 days",
        "tropical highland wheat, 160-190 days",
    ]
    # GAEZ v4 Table A4-6.1: the thermal climates each type is kept out of.
    assert types["spring wheat"]["not_in"] == ["tropical lowland", "tropical highland", "arctic"]
    assert types["tropical highland wheat, 100-145 days"]["not_in"] == [
        "temperate", "boreal", "arctic",
    ]  # fmt: skip
    assert "tropical lowland" in types["tropical highland wheat, 160-190 days"]["not_in"]
    # Table A4-3.3: tropical wheat's NDN16.
    for name in ("tropical highland wheat, 100-145 days", "tropical highland wheat, 160-190 days"):
        assert types[name]["min_temp_days"] == {"below_c": 16, "at_least": [120, 10, 10]}
    # Every type is judged on GAEZ's agro-climatic constraints by its own rows.
    rows = [envelope["winter_season"]["agro_climatic"]]
    rows += [block["agro_climatic"] for block in envelope["gaez_seasons"]]
    assert rows == [
        "Winter wheat",
        "Wheat (subtropical cultivars)",
        "Spring wheat",
        "Wheat (tropical highland cultivars)",
        "Wheat (tropical highland cultivars)",
    ]
    assert envelope["agro_climatic_constraints"]["input_level"] == "low"
    assert set(envelope["thresholds"]) == {"annual_precipitation_mm", "frost_index"}
    rain = envelope["thresholds"]["annual_precipitation_mm"]
    assert _bounds(rain) == [300.0, 750.0, 900.0, 1600.0]
    assert _bounds(envelope["thresholds"]["frost_index"]) == [0.0, 0.0, 0.570, 0.570]
    sources = profile["threshold_sources"]
    assert "Ecocrop" in sources["annual_precipitation_mm"]
    assert "Recocrop" in sources["annual_precipitation_mm"]
    for key in ("water_balance", "winter_season", "gaez_seasons", "agro_climatic_constraints"):
        assert "doi:10.4060/cb4744en" in sources[key]
    assert "Nelson and Outcalt" in sources["frost_index"]
    assert not profile.get("uncited")
    assert "35" in profile["not_scored"]["heat at grain filling"]


def test_wheat_scores_winter_wheat_by_gaez_v4s_hibernating_crop_test():
    # GAEZ v4 Model Documentation (FAO & IIASA 2021): Table A4-3.2 note,
    # Table A4-4.1 (winter wheat 5/15/-1, VD0 10, VD100 45), Table A4-1.3.
    profile = load_profile_from_yaml(_PROFILES_DIR / "wheat.yaml")
    winter = profile["climate_envelope"]["winter_season"]
    assert winter["method"] == "gaez_winter"
    assert winter["dormancy_below_c"] == 5.0 and winter["dormancy_max_days"] == 200
    assert winter["cold_kill_c"] == {"oceanic": -8.0, "continental": -11.0}
    assert winter["vernalization"] == {
        "tvn": -1.0,
        "tvopt": 5.0,
        "tvx": 15.0,
        "vd0": 10.0,
        "vd100": 45.0,
        "after_days": 60,
    }
    assert [(c["pre_days"], c["post_days"], c["heat_units"]) for c in winter["cycles"]] == [
        (35, 105, [1300, 1400, 2050, 2300]),
        (40, 120, [1400, 1500, 2200, 2500]),
        (45, 135, [1500, 1600, 2350, 2700]),
        (50, 150, [1600, 1700, 2500, 2900]),
    ]
    source = profile["threshold_sources"]["winter_season"]
    assert "GAEZ" in source and "10.4060/cb4744en" in source and "RR-02-002" in source


@pytest.mark.parametrize(
    ("crop", "anchor_id", "source_text"),
    [
        ("wine_grape", "mendoza_argentina", "Udall Center"),
        ("wheat", "punjab_pakistan", "Zaveri"),
    ],
)
def test_irrigated_anchors_are_marked_and_say_how_we_know(crop, anchor_id, source_text):
    profile = load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml")
    (anchor,) = [a for a in profile["calibration_anchors"] if a["id"] == anchor_id]
    assert anchor["water"] == "irrigated"
    assert source_text in anchor["water_source"]


def test_sfax_olives_are_rainfed():
    # Dry-farmed at about 200 mm a year with wide tree spacing: a rain-fed
    # finding about Ecocrop's rainfall floor, not an irrigation case.
    profile = load_profile_from_yaml(_PROFILES_DIR / "olive.yaml")
    (sfax,) = [a for a in profile["calibration_anchors"] if "Sfax" in a["name"]]
    assert sfax.get("water", "rainfed") == "rainfed"


def test_coffee_scores_the_coldest_months_minimum_from_sys_via_gruter():
    # Sys et al. 1993 via Grüter et al. 2022 Table 1: S1 10-19, S2 7-10 and
    # 19-21, S3 4-7 and 21-23, N < 4 and > 23 °C. Optimum = S1, zero at N.
    profile = load_profile_from_yaml(_PROFILES_DIR / "coffee.yaml")
    bounds = profile["climate_envelope"]["thresholds"]["coldest_month_min_temp_c"]
    assert _bounds(bounds) == [4.0, 10.0, 19.0, 23.0]
    source = profile["threshold_sources"]["coldest_month_min_temp_c"]
    assert "Grüter" in source and "Sys" in source
    assert "frost" not in (profile.get("not_scored") or {})


_RETIRED_PLUGIN_KEYS = (
    "frost_threshold_c",
    "precip_viable_min_mm",
    "precip_optimal_min_mm",
    "heat_max_threshold_c",
)


@pytest.mark.parametrize("path", sorted(_PROFILES_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_no_profile_keeps_the_retired_plugins_uncited_thresholds(path):
    # Read by the frost, drought and heat plugins, retired December 2026: they
    # were never cited, and the drought keys repeated the envelope's rainfall.
    profile = load_profile_from_yaml(path)
    assert [k for k in _RETIRED_PLUGIN_KEYS if k in profile] == []


def test_the_sidama_anchor_is_drawn_from_published_zones_and_elevations():
    # Redrawn December 2026: the 3x4 degree box took in the Borana plateau, the
    # rift floor and the Bale highlands, where no coffee grows.
    profile = load_profile_from_yaml(_PROFILES_DIR / "coffee.yaml")
    (sidama,) = [a for a in profile["calibration_anchors"] if a["id"] == "yirgacheffe_sidama"]
    assert sidama["bbox"] == [37.90, 5.84, 39.14, 7.17]
    assert "geoBoundaries" in sidama["bbox_source"]
    assert "Sidama" in sidama["bbox_source"] and "Gedio" in sidama["bbox_source"]
    assert sidama["elevation_m"] == [991, 2263]
    assert "Moat" in sidama["elevation_source"]
    assert "10.1038/nplants.2017.81" in sidama["elevation_source"]
