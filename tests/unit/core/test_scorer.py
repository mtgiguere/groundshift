from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from groundshift.core.scorer import Scorer
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.layer_data import LayerData
from groundshift.models.plugin_metadata import PluginMetadata
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.time_range import TimeRange
from groundshift.plugins.base import GroundshiftPlugin
from groundshift.plugins.registry import PluginRegistry

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
TIME_RANGE = TimeRange(start=datetime(2022, 1, 1), end=datetime(2023, 1, 1))
CROP_PROFILE: dict = {"crop_id": "coffee"}


def _da(value: float) -> xr.DataArray:
    return xr.DataArray(np.array([[value]]))


def test_scorer_with_no_plugins_returns_envelope_unchanged():
    registry = PluginRegistry()
    scorer = Scorer(registry)
    result = scorer.run(_da(0.65), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.score.mean()) == 0.65
    assert float(result.confidence.mean()) == 1.0


def test_scorer_returns_suitability_result():
    registry = PluginRegistry()
    result = Scorer(registry).run(_da(0.5), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert isinstance(result, SuitabilityResult)


def test_scorer_stress_plugin_reduces_score(make_plugin):
    registry = PluginRegistry()
    registry.register(make_plugin("p1", factor=0.5, probability=1.0, threat_tier="stress"))
    result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.score.mean()) < 0.8


def test_scorer_zero_probability_plugin_leaves_score_unchanged(make_plugin):
    registry = PluginRegistry()
    registry.register(make_plugin("p1", factor=0.0, probability=0.0, threat_tier="stress"))
    result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.score.mean()) == 0.8


def test_scorer_skips_plugin_that_rejects_crop_profile():
    class _RejectingPlugin(GroundshiftPlugin):
        @property
        def metadata(self) -> PluginMetadata:
            return PluginMetadata(
                plugin_id="rejector",
                name="Rejector",
                version="0.1.0",
                description="",
                author="Test",
                compatible_crops=[],
                data_sources=[],
                requires_network=False,
                phase_applicability=["describe"],
                threat_tier="stress",
            )

        def validate_config(self, crop_profile: dict) -> bool:
            return False

        def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
            raise AssertionError("fetch_data must not be called")

        def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
            raise AssertionError("score must not be called")

        def describe(self, score: SuitabilityModifier) -> str:
            return ""

    registry = PluginRegistry()
    registry.register(_RejectingPlugin())
    result = Scorer(registry).run(_da(0.7), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.score.mean()) == 0.7
    assert float(result.confidence.mean()) == 1.0


def test_scorer_with_two_plugins_aggregates_confidence(make_plugin):
    registry = PluginRegistry()
    registry.register(make_plugin("p1", factor=1.0, confidence=0.4))
    registry.register(make_plugin("p2", factor=1.0, confidence=0.8))
    result = Scorer(registry).run(_da(0.5), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.confidence.mean()) == pytest.approx(0.6)


def test_existential_tier_plugin_applies_liebig_ceiling_not_multiplicative(make_plugin):
    # existential factor=0.3, envelope=0.8:
    #   correct (existential): min(0.8, 0.3) = 0.3
    #   wrong   (stress bug):  0.8 × 0.3    = 0.24
    registry = PluginRegistry()
    registry.register(make_plugin("p1", factor=0.3, probability=1.0, threat_tier="existential"))
    result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
    assert float(result.score.mean()) == pytest.approx(0.3)


def test_a_plugin_on_its_own_grid_is_placed_on_the_score_grid(tmp_path):
    # Plugin files come on 1° and 0.1° grids, latitude south to north; the
    # score is on WorldClim's 10′ grid. Combined as they were, no cell was left.
    from groundshift.plugins.layer_io import read_layer

    lats = np.arange(-89.5, 90.0, 1.0)
    lons = np.arange(-179.5, 180.0, 1.0)
    factor = np.where(lats[:, None] > 9.0, 0.0, 1.0) * np.ones((1, lons.size))  # 0 north of 9° N
    path = tmp_path / "layer.nc"
    xr.DataArray(factor, coords={"lat": lats, "lon": lons}, dims=["lat", "lon"]).to_dataset(
        name="factor"
    ).to_netcdf(path)

    class _FilePlugin(GroundshiftPlugin):
        @property
        def metadata(self) -> PluginMetadata:
            return _meta("from_file", ["describe"], "existential")

        def validate_config(self, crop_profile: dict) -> bool:
            return True

        def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
            return LayerData(
                "from_file", region, time_range, read_layer(path, region), {}, "a 1° file"
            )

        def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
            f = layer_data.data
            return SuitabilityModifier(
                plugin_id="from_file",
                region=layer_data.region,
                factor_value=f,
                probability=xr.ones_like(f),
                confidence=xr.ones_like(f),
                metadata={"threat_tier": "existential"},
            )

        def describe(self, score: SuitabilityModifier) -> str:
            return ""

    registry = PluginRegistry()
    registry.register(_FilePlugin())
    region = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
    y = np.arange(15.0 - 1 / 12, 3.0, -1 / 6)
    x = np.arange(35.0 + 1 / 12, 42.0, 1 / 6)
    envelope = xr.DataArray(
        np.full((y.size, x.size), 0.8), coords={"y": y, "x": x}, dims=("y", "x")
    )
    result = Scorer(registry).run(envelope, region, TIME_RANGE, CROP_PROFILE, phase="describe")

    assert result.score.shape == envelope.shape
    np.testing.assert_array_equal(result.score.y.values, y)
    assert not bool(result.score.isnull().any())
    assert float(result.score.sel(y=12.0, method="nearest").max()) == 0.0  # ceiling 0
    assert float(result.score.sel(y=5.0, method="nearest").min()) == pytest.approx(0.8)


def _meta(plugin_id: str, phases: list[str], tier: str = "stress") -> PluginMetadata:
    return PluginMetadata(
        plugin_id=plugin_id,
        name=plugin_id.title(),
        version="0.1.0",
        description="",
        author="Test",
        compatible_crops=["*"],
        data_sources=[],
        requires_network=False,
        phase_applicability=phases,
        threat_tier=tier,
    )


class TestPhases:
    """A plugin touches only the phases it names (PluginMetadata.phase_applicability)."""

    def test_a_predict_plugin_does_not_touch_a_describe_score(self, make_plugin):
        registry = PluginRegistry()
        registry.register(make_plugin("future_only", factor=0.0, phases=("predict",)))
        result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
        assert float(result.score.mean()) == pytest.approx(0.8)
        assert result.plugins == ()

    def test_a_predict_plugin_changes_a_predict_score(self, make_plugin):
        registry = PluginRegistry()
        registry.register(make_plugin("future_only", factor=0.0, phases=("predict",)))
        result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="predict")
        assert float(result.score.mean()) == pytest.approx(0.0)

    def test_a_prescribe_plugin_never_touches_a_score(self, make_plugin):
        registry = PluginRegistry()
        registry.register(make_plugin("context", factor=0.0, phases=("prescribe",)))
        for phase in ("describe", "predict"):
            result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase=phase)
            assert float(result.score.mean()) == pytest.approx(0.8)

    @pytest.mark.parametrize("phase", ["prescribe", "forecast", ""])
    def test_only_describe_and_predict_produce_scores(self, phase):
        with pytest.raises(ValueError, match="describe or predict"):
            Scorer(PluginRegistry()).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase=phase)


class TestTheResultNamesItsPlugins:
    """Every output names its data: the plugins that changed a score and theirs."""

    def test_no_plugins_no_names(self):
        result = Scorer(PluginRegistry()).run(
            _da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe"
        )
        assert result.plugins == ()

    def test_each_plugin_that_ran_is_named_with_its_data(self, make_plugin):
        registry = PluginRegistry()
        registry.register(make_plugin("p1", factor=0.5))
        registry.register(make_plugin("p2", factor=0.9))
        result = Scorer(registry).run(_da(0.8), REGION, TIME_RANGE, CROP_PROFILE, phase="describe")
        assert result.plugins == ("p1: p1 test layer", "p2: p2 test layer")
