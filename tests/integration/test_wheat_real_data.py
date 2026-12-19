"""Wheat's Ecocrop planting window on real climate: wheat regions score, places
wheat cannot grow do not, and the limitation the profile declares shows.

Uses the CLI's default baseline (WorldClim 2.1 historical monthly weather,
1981-2000); skipped when it is missing (python scripts/ingest/download_worldclim_historical.py).
"""

from pathlib import Path

import numpy as np
import pytest

from groundshift.cli import baseline_source
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox

_PROFILE = Path(__file__).parents[2] / "crop_profiles" / "wheat.yaml"


@pytest.fixture(scope="module")
def score():
    try:
        source, time_range = baseline_source()
        profile = load_profile_from_yaml(_PROFILE)

        def _score(bbox):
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


@pytest.mark.integration
def test_winter_wheat_country_scores_low_as_the_profile_declares(score):
    # Kansas: listed under not_scored (winter wheat). If this starts passing
    # 0.5, winter wheat is being modelled and the declaration must change.
    assert score((-99.5, 37.5, -98.0, 39.0)) < 0.5
