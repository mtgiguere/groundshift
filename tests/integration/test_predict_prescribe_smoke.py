"""
End-to-end smoke tests for Predict and Prescribe on real data, for every crop profile.

Until December 2026, Predict had never run on a real crop profile: it raised
KeyError on 'altitude_m' for all of them, and Prescribe subtracted a ~1.25°
projection from the 10′ baseline, which xarray aligned to a near-empty grid.
Every unit test passed, because each used synthetic data shaped to fit the
code. These tests run the real chain on real files so that kind of gap
cannot hide again.

Requires the WorldClim baseline and one CMIP6 projection file on disk:
    python scripts/ingest/download_worldclim.py
    python scripts/ingest/download_worldclim_future.py \
        --gcm MRI-ESM2-0 --scenario ssp585 --horizon 2060
Each profile also runs on the 1981-2000 baseline averaged from WorldClim's
historical monthly weather, whose climate and elevation layers must line up
with each other and with the projections:
    python scripts/ingest/download_worldclim_historical.py --period 1981-2000
Skipped automatically when they are missing.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from groundshift.core.envelope.calculators import load_calculators, load_et0
from groundshift.core.envelope.humidity import WorldClimHumiditySource
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.worldclim_future_source import WorldClimFutureSource
from groundshift.core.envelope.worldclim_monthly_provider import (
    WorldClimHistoricalProvider,
    WorldClimNormalsProvider,
)
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.core.phases.describe import DescribePhaseRunner
from groundshift.core.phases.predict import PredictPhaseRunner
from groundshift.core.phases.prescribe import PrescribePhaseRunner
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange
from groundshift.plugins.registry import PluginRegistry
from scripts.check_et0 import input_filenames

_ROOT = Path(__file__).parents[2]
_BASELINE_DIR = _ROOT / "data" / "worldclim" / "10m"
_FUTURE_DIR = _ROOT / "data" / "worldclim" / "future"
_PROFILES = sorted((_ROOT / "crop_profiles").glob("*.yaml"))

# One model, scenario and period keeps this fast; the grid and variable
# handling under test are the same for all of them.
_GCM, _SCENARIO, _HORIZON = "MRI-ESM2-0", "ssp585", 2060
_BASELINE_RANGE = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))
_HISTORICAL_PERIOD = "1981-2000"
_BASELINES = ["worldclim_normals", "historical_1981_2000"]

# Ethiopian highlands and surrounding lowland: a mix of suitable and
# unsuitable land for most crops, so scores vary.
_REGION = BoundingBox(min_lon=35.0, min_lat=5.0, max_lon=40.0, max_lat=10.0)


def _skip_if_no_data() -> None:
    source = WorldClimFutureSource(_FUTURE_DIR, _BASELINE_DIR, gcms=[_GCM])
    future_files = [_FUTURE_DIR / n for n in source.filenames(_GCM, _SCENARIO, _HORIZON)]
    baseline_files = [_BASELINE_DIR / name for name in input_filenames()]
    if not all(f.exists() for f in baseline_files + future_files):
        pytest.skip(
            "WorldClim baseline or CMIP6 projection not on disk — see this module's docstring"
        )


def _baseline(kind: str):
    if kind == "worldclim_normals":
        provider = WorldClimNormalsProvider(_BASELINE_DIR)
    else:
        if not (_BASELINE_DIR / _HISTORICAL_PERIOD / "wc2.1_10m_prec_12.tif").exists():
            pytest.skip(f"{_HISTORICAL_PERIOD} baseline not built — see this module's docstring")
        provider = WorldClimHistoricalProvider(_BASELINE_DIR, _HISTORICAL_PERIOD)
    # As the CLI's baseline: relative humidity, and Penman-Monteith's radiation and
    # wind, from WorldClim's normals for every period.
    return MonthlyClimateSource(
        provider,
        static=WorldClimElevationSource(_BASELINE_DIR),
        calculators=load_calculators(),
        held=WorldClimHumiditySource(_BASELINE_DIR),
        et0=load_et0().worldclim(_BASELINE_DIR),
    )


@pytest.fixture(
    scope="module",
    params=[(p, b) for p in _PROFILES for b in _BASELINES],
    ids=lambda param: f"{param[0].stem}-{param[1]}",
)
def phases(request):
    _skip_if_no_data()
    profile_path, baseline_kind = request.param
    # Scored as a run scores it: rain-fed, rain judged the crop's own way.
    profile = for_water_regime(load_profile_from_yaml(profile_path), "rainfed")
    baseline = _baseline(baseline_kind)
    future = WorldClimFutureSource(
        _FUTURE_DIR,
        _BASELINE_DIR,
        gcms=[_GCM],
        calculators=load_calculators(),
        et0=load_et0().worldclim(_BASELINE_DIR),
    )
    registry = PluginRegistry()
    described = DescribePhaseRunner(baseline, registry).run(profile, _REGION, _BASELINE_RANGE)
    predicted = PredictPhaseRunner(future, registry, [_SCENARIO], [_HORIZON]).run(
        profile, _REGION, _BASELINE_RANGE
    )
    prescribed = PrescribePhaseRunner().run(described, predicted)
    return described, predicted, prescribed


def _land(score) -> np.ndarray:
    return ~np.isnan(score.values)


@pytest.mark.integration
def test_predict_scores_are_in_unit_range(phases):
    _, predicted, _ = phases
    values = predicted.projections[0].suitability.score.values
    values = values[~np.isnan(values)]
    assert values.size > 0
    assert values.min() >= 0.0
    assert values.max() <= 1.0


@pytest.mark.integration
def test_projection_is_on_the_baseline_grid(phases):
    described, predicted, _ = phases
    current = described.suitability.score
    future = predicted.projections[0].suitability.score
    assert future.shape == current.shape
    np.testing.assert_allclose(future.x.values, current.x.values)
    np.testing.assert_allclose(future.y.values, current.y.values)


@pytest.mark.integration
def test_change_surface_covers_the_land_both_phases_scored(phases):
    # Mismatched grids made this surface near-empty; it must keep every cell
    # that has both a current and a projected score.
    described, predicted, prescribed = phases
    both = _land(described.suitability.score) & _land(predicted.projections[0].suitability.score)
    delta = prescribed.change_projections[0].delta
    assert both.sum() > 0
    assert int((~np.isnan(delta.values)).sum()) == int(both.sum())
