"""Maize the FAO way on real climate: GAEZ v4's three maize types, each judged on
its crop water balance and its agro-climatic constraints (GAEZ v4 Appendix 5-1).
Maize regions score, places maize cannot grow do not, and the constraints lower
a humid lowland. Scored as a run scores it: rain-fed, low inputs.

Uses the CLI's default baseline (WorldClim 2.1 historical monthly weather,
1981-2000) and GAEZ v4's constraint tables; skipped when either is missing
(python scripts/ingest/download_worldclim_historical.py,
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

_PROFILE = Path(__file__).parents[2] / "crop_profiles" / "maize.yaml"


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

        _score((-94.0, 41.5, -93.5, 42.0))
    except (FileNotFoundError, SystemExit):
        pytest.skip(
            "WorldClim historical monthly data missing — run download_worldclim_historical.py"
        )
    return _score


@pytest.mark.integration
@pytest.mark.parametrize(
    "bbox",
    [(-94.0, 41.5, -93.0, 42.5), (36.5, 7.5, 37.5, 8.5), (-89.0, 13.5, -88.0, 14.5)],
    ids=["Iowa", "Jimma highlands", "Central America Pacific"],
)
def test_maize_regions_score_well(score, bbox):
    assert score(bbox) > 0.6


@pytest.mark.integration
@pytest.mark.parametrize("bbox", [(5, 22, 10, 26), (100, 60, 110, 65)], ids=["Sahara", "Siberia"])
def test_places_maize_cannot_grow_score_near_zero(score, bbox):
    assert score(bbox) < 0.05


@pytest.mark.integration
def test_the_agro_climatic_constraints_lower_a_humid_lowland(score):
    # The Congo basin: a growing period all year, where GAEZ v4 rates the losses
    # to pests, diseases, yield formation and wet fields high (Appendix 5-1).
    congo = (21.0, -1.0, 22.0, 0.0)
    unconstrained = copy.deepcopy(load_profile_from_yaml(_PROFILE))
    envelope = unconstrained["climate_envelope"]
    envelope.pop("agro_climatic_constraints")
    envelope["thresholds"].pop("annual_precipitation_mm")  # or Ecocrop's cap judges instead
    for season in envelope["gaez_seasons"]:
        season.pop("agro_climatic")
    constrained = score(congo)
    assert constrained < 0.8 * score(congo, unconstrained)
    assert constrained > 0.3  # GAEZ v5 rates the Congo maize 0.61 (climate only)
