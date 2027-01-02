"""Wheat's seasons on real climate (GAEZ v4's winter, sub-tropical, spring and
tropical highland wheat, each judged on GAEZ v4's crop water balance and
agro-climatic constraints): wheat regions score, places wheat cannot grow do
not, and the limitation the profile declares shows. Scored as a run scores it:
rain-fed, water judged by the balance unless the test says otherwise.

Uses the CLI's default baseline (WorldClim 2.1 historical monthly weather,
1981-2000); skipped when it is missing (python scripts/ingest/download_worldclim_historical.py).
"""

from pathlib import Path

import numpy as np
import pytest

from groundshift.cli import baseline_source
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox

_PROFILE = Path(__file__).parents[2] / "crop_profiles" / "wheat.yaml"


@pytest.fixture(scope="module")
def score():
    try:
        source, time_range = baseline_source()
        raw = load_profile_from_yaml(_PROFILE)

        def _score(bbox, rainfall=None):
            profile = for_water_regime(raw, "rainfed", rainfall)
            region = BoundingBox(min_lon=bbox[0], min_lat=bbox[1], max_lon=bbox[2], max_lat=bbox[3])
            return float(np.nanmean(compute_envelope(profile, source, region, time_range).values))

        _score((1.2, 48.0, 2.0, 48.5))
    except (FileNotFoundError, SystemExit):
        pytest.skip(
            "WorldClim historical monthly data missing — run download_worldclim_historical.py"
        )
    return _score


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(1.2, 48.0, 2.0, 48.5), (-62, -36, -60, -34), (39.0, 7.5, 39.8, 8.3)],
    ids=["Beauce", "Pampas", "Arsi highlands"],
)
def test_wheat_regions_score_well(score, bbox):
    assert score(bbox) > 0.6


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(-65, -5, -60, 0), (5, 22, 10, 26), (20, -2, 24, 2)],
    ids=["Amazon", "Sahara", "Congo basin"],
)
def test_places_wheat_cannot_grow_score_near_zero(score, bbox):
    assert score(bbox) < 0.05


_WINTER_BELTS = {
    "Kansas": (-99.5, 37.5, -98.0, 39.0),
    "Poltava, Ukraine": (33.0, 49.0, 35.0, 50.0),
    "Henan, North China Plain": (113.0, 34.0, 115.0, 35.0),
    "Montana": (-111.0, 47.0, -108.0, 48.5),
}


@pytest.fixture(scope="module")
def winter_test(score):  # score skips when the data is missing
    """GAEZ v4's winter-wheat test alone, on WorldClim 1981-2000."""
    from groundshift.cli import baseline_source
    from groundshift.core.envelope.winter import WinterSeason

    source, time_range = baseline_source()
    block = load_profile_from_yaml(_PROFILE)["climate_envelope"]["winter_season"]
    calculator = WinterSeason.from_profile(block).calculator()

    def _score(bbox):
        region = BoundingBox(min_lon=bbox[0], min_lat=bbox[1], max_lon=bbox[2], max_lat=bbox[3])
        return float(source.compute(calculator, region, time_range).mean())

    return _score


@pytest.mark.integration
@pytest.mark.parametrize("place", sorted(_WINTER_BELTS))
def test_winter_wheat_belts_pass_the_winter_test(winter_test, place):
    assert winter_test(_WINTER_BELTS[place]) > 0.9


@pytest.mark.integration
def test_siberian_winters_are_too_long_for_winter_wheat(winter_test):
    assert winter_test((100.0, 60.0, 110.0, 65.0)) < 0.05


@pytest.mark.integration
@pytest.mark.parametrize("place", ["Kansas", "Poltava, Ukraine"])
def test_winter_wheat_belts_with_rain_in_their_season_score_well(score, place):
    # Kansas's summers are too hot for a spring season; with winter wheat it
    # scores well. Poltava's 520 mm a year held it to 0.49 on Ecocrop's annual
    # rainfall (optimum 750-900 mm); judged on the water the crop gets while it
    # grows, it scores 0.69 (GAEZ v5's moisture factor: 0.75).
    assert score(_WINTER_BELTS[place]) > 0.6


@pytest.mark.integration
def test_rain_that_falls_after_the_harvest_does_not_water_the_crop(score):
    # Henan's 650 mm a year pass Ecocrop's annual rainfall, but most falls in the
    # July-August monsoon, between harvest in June and sowing in October, and the
    # summer's evaporation takes it: rain-fed winter wheat is short of water.
    henan = _WINTER_BELTS["Henan, North China Plain"]
    assert score(henan, "annual") > 0.7
    assert 0.3 < score(henan) < 0.55


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(40, 36, 42, 37), (116, -33, 118, -31), (-5.5, 33.5, -4.5, 34.2)],
    ids=["NE Syria", "WA wheatbelt", "Morocco Saiss"],
)  # fmt: skip
def test_winter_rain_lands_score_on_the_rain_their_wheat_grows_in(score, bbox):
    # Little rain a year (Ecocrop's annual rainfall: 0.13 to 0.37), but it falls
    # in the cool season, when wheat grows there.
    assert score(bbox, "annual") < 0.4
    assert score(bbox) > 0.55


@pytest.fixture(scope="module")
def subtropical_test(score):  # score skips when the data is missing
    """GAEZ v4's sub-tropical wheat alone, with its thermal climates, on WorldClim 1981-2000."""
    from tests.season_score import one_season_score

    source, time_range = baseline_source()
    seasons = load_profile_from_yaml(_PROFILE)["climate_envelope"]["gaez_seasons"]
    (block,) = [s for s in seasons if s["name"] == "sub-tropical wheat"]

    def _score(bbox):
        region = BoundingBox(min_lon=bbox[0], min_lat=bbox[1], max_lon=bbox[2], max_lat=bbox[3])
        return float(np.nanmean(one_season_score(block, source, region, time_range).values))

    return _score


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(40, 36, 42, 37), (116, -33, 118, -31), (-62, -36, -60, -34), (73.0, 29.0, 77.0, 32.5),
     (39.0, 7.5, 39.8, 8.3)],
    ids=["NE Syria", "WA wheatbelt", "Pampas", "Punjab", "Arsi (tropical highland)"],
)  # fmt: skip
def test_subtropical_wheat_suits_wheat_lands_with_mild_winters(subtropical_test, bbox):
    assert subtropical_test(bbox) > 0.9


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [_WINTER_BELTS["Kansas"], _WINTER_BELTS["Poltava, Ukraine"], (1.2, 48.0, 2.0, 48.5),
     (-65, -5, -60, 0), (20, -2, 24, 2)],
    ids=["Kansas", "Poltava", "Beauce", "Amazon", "Congo basin"],
)  # fmt: skip
def test_subtropical_wheat_needs_mild_winters_outside_the_tropical_lowland(subtropical_test, bbox):
    # A day below 5 °C rules it out (LGPT05 >= 365), and so does the tropical lowland.
    assert subtropical_test(bbox) == 0.0


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox", [(75.5, 22.5, 77.5, 24.0), (74, 18, 76, 20)], ids=["Malwa", "Maharashtra"]
)
def test_central_indias_wheat_is_grown_from_tropical_highland_cultivars(score, bbox):
    # GAEZ v4 grows its tropical highland wheat cultivars (100-145 days) in the
    # tropical lowland too (Table A4-6.1), and GAEZ v5 rates these boxes 0.62 and
    # 0.60. Without them they scored 0.23 and 0.37; with them 0.55 and 0.59.
    assert score(bbox) > 0.45


@pytest.mark.integration
def test_spring_wheat_suits_the_northern_plains(score):
    # Saskatchewan: GAEZ v4's spring wheat, sown as it warms (0.56 with Ecocrop's
    # season, 0.68 with GAEZ's; GAEZ v5's climate-only layer 0.95, its water
    # factor higher than ours in dry continental belts).
    assert score((-107, 50, -104, 52)) > 0.6


@pytest.mark.integration
def test_no_wheat_on_permafrost(score):
    # Central Yakutia: GAEZ's spring wheat scored it 0.19 until GAEZ's permafrost
    # rule (frost index above 0.570) set it to 0, as GAEZ v5 has it.
    assert score((127, 61, 132, 63.5)) < 0.05


@pytest.mark.integration
def test_the_karacadag_lowland_scores_autumn_sown_wheat(score):
    # The southern strip of the Karacadağ anchor, two-thirds of it lowland with no
    # day below 5 °C: 0.24 before sub-tropical wheat was scored, 0.35 with it.
    assert score((38.0, 37.0, 40.5, 37.3)) > 0.3
