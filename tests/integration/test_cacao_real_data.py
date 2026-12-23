"""Cacao the FAO way on real climate: GAEZ v4's common and hybrid cocoa, scored
over the year on heat, the year's 5 °C classes and relative humidity, with the
harvest-index rule for a short growing period and the agro-climatic constraints.
Scored as a run scores it: rain-fed, low inputs.

Uses the CLI's default baseline (WorldClim 2.1 historical monthly weather,
1981-2000, with relative humidity from WorldClim's 1970-2000 vapour pressure)
and GAEZ v4's constraint tables; skipped when either is missing
(python scripts/ingest/download_worldclim.py,
python scripts/ingest/download_worldclim_historical.py,
python scripts/ingest/download_gaez_tables.py).
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from groundshift.cli import baseline_source
from groundshift.core.envelope.agro_climatic import ConstraintTables
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox

_PROFILE = Path(__file__).parents[2] / "crop_profiles" / "cacao.yaml"


@pytest.fixture(scope="module")
def score():
    try:
        ConstraintTables.load()
    except ValueError:
        pytest.skip("GAEZ v4 tables missing — run download_gaez_tables.py")
    try:
        source, time_range = baseline_source()
        raw = load_profile_from_yaml(_PROFILE)

        def _score(bbox, profile=None):
            profile = for_water_regime(profile or raw, "rainfed", None)
            region = BoundingBox(min_lon=bbox[0], min_lat=bbox[1], max_lon=bbox[2], max_lat=bbox[3])
            return float(np.nanmean(compute_envelope(profile, source, region, time_range).values))

        _score((-2.5, 6.0, -2.0, 6.5))
    except (FileNotFoundError, SystemExit):
        pytest.skip(
            "WorldClim monthly data missing — run download_worldclim.py and "
            "download_worldclim_historical.py"
        )
    return _score


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(-7.5, 5.0, -5.0, 7.0), (-3.0, 5.5, -1.0, 7.5), (-39.5, -15.5, -39.0, -14.5)],
    ids=["Cote d'Ivoire southwest", "Ashanti", "Bahia"],
)
def test_cocoa_regions_score_well(score, bbox):
    # GAEZ v5 (climate only, low inputs, rain-fed) rates the first two 0.85 and 0.77.
    assert score(bbox) > 0.7


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(5, 22, 10, 26), (100, 60, 110, 65), (38.0, 6.0, 39.0, 7.0)],
    ids=["Sahara", "Siberia", "Sidama highlands"],
)
def test_places_cocoa_cannot_grow_score_near_zero(score, bbox):
    assert score(bbox) < 0.05


@pytest.mark.integration
def test_the_dry_seasons_humidity_keeps_cocoa_out_of_the_northern_savanna(score):
    # Northern Ghana, beyond the cocoa belt: warm enough, but the Harmattan dries the
    # air below GAEZ's limits (Table A4-3.10: annual mean and driest month). GAEZ v5
    # rates it 0.
    volta_north = (-1.0, 8.5, 0.0, 9.5)
    no_humidity = copy.deepcopy(load_profile_from_yaml(_PROFILE))
    for season in no_humidity["climate_envelope"]["gaez_seasons"]:
        season["humidity"] = []
    assert score(volta_north) < 0.05
    assert score(volta_north, no_humidity) > 0.4
