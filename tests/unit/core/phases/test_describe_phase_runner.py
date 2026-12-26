from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.imagery.imagery_source import ImagerySource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.describe_result import DescribeResult
from groundshift.models.time_range import TimeRange
from groundshift.models.trend_result import TrendResult
from groundshift.plugins.registry import PluginRegistry

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
TIME_RANGE = TimeRange(start=datetime(2020, 1, 1), end=datetime(2021, 1, 1))

_PROFILE = {
    "crop_id": "coffee_arabica",
    "climate_envelope": {
        "thresholds": {
            "mean_annual_temp_c": {
                "viable_min": 15.0,
                "optimal_min": 18.0,
                "optimal_max": 24.0,
                "viable_max": 30.0,
            },
            "annual_precipitation_mm": {
                "viable_min": 1200.0,
                "optimal_min": 1500.0,
                "optimal_max": 2500.0,
                "viable_max": 3000.0,
            },
        }
    },
}


class _ConstantSource(ClimateDataSource):
    def provenance(self) -> str:
        return "synthetic test climate"

    def __init__(self, values: dict[str, float]) -> None:
        self._values = values

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        return xr.DataArray(np.full((4, 4), self._values[variable]))


class _ConstantImagerySource(ImagerySource):
    """One value everywhere, for "ndvi" and "ndvi_trend"; with years, each year's
    NDVI too ("ndvi_years", as LandsatSource gives it), else a KeyError as from a
    source that has none."""

    def __init__(self, value: float, years: xr.DataArray | None = None) -> None:
        self._value = value
        self._years = years

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable == "ndvi_years":
            if self._years is None:
                raise KeyError(variable)
            return self._years
        return xr.DataArray(np.full((4, 4), self._value))


def _make_runner(
    source: ClimateDataSource,
    registry: PluginRegistry | None = None,
    landsat_source: ImagerySource | None = None,
):
    from groundshift.core.phases.describe import DescribePhaseRunner

    return DescribePhaseRunner(source, registry or PluginRegistry(), landsat_source=landsat_source)


def test_describe_phase_runner_returns_describe_result():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert isinstance(result, DescribeResult)


def test_describe_phase_runner_result_fields_are_dataarrays():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert isinstance(result.suitability.score, xr.DataArray)
    assert isinstance(result.suitability.confidence, xr.DataArray)


def test_describe_phase_runner_optimal_climate_no_plugins_scores_one():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    import pytest

    assert float(result.suitability.score.mean()) == pytest.approx(1.0)


def test_describe_phase_runner_impossible_climate_scores_zero():
    source = _ConstantSource({"mean_annual_temp_c": 5.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    import pytest

    assert float(result.suitability.score.mean()) == pytest.approx(0.0)


def test_describe_phase_runner_passes_envelope_as_gate_to_scorer():
    """Envelope zero must produce zero final score even if plugins would push higher."""
    from groundshift.models.layer_data import LayerData
    from groundshift.models.plugin_metadata import PluginMetadata
    from groundshift.models.suitability_modifier import SuitabilityModifier
    from groundshift.plugins.base import GroundshiftPlugin

    class _OptimisticPlugin(GroundshiftPlugin):
        """Always returns a perfect-score modifier regardless of climate."""

        @property
        def metadata(self) -> PluginMetadata:
            return PluginMetadata(
                plugin_id="optimistic",
                name="Optimistic",
                version="0.1.0",
                description="Always happy",
                author="test",
                compatible_crops=["coffee_arabica"],
                data_sources=[],
                requires_network=False,
                phase_applicability=["describe"],
                threat_tier="stress",
            )

        def validate_config(self, crop_profile: dict) -> bool:
            return True

        def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
            return LayerData(
                plugin_id="optimistic",
                region=region,
                time_range=time_range,
                data=xr.DataArray(np.ones((4, 4))),
                metadata={},
                provenance="ones",
            )

        def describe(self, score: SuitabilityModifier) -> str:
            return "optimistic"

        def score(self, layer: LayerData, crop_profile: dict) -> SuitabilityModifier:
            ones = xr.DataArray(np.ones((4, 4)))
            return SuitabilityModifier(
                plugin_id="optimistic",
                region=layer.region,
                factor_value=ones,
                probability=ones,
                confidence=ones,
                metadata={"threat_tier": "stress"},
            )

    registry = PluginRegistry()
    registry.register(_OptimisticPlugin())
    source = _ConstantSource({"mean_annual_temp_c": 5.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source, registry)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)

    import pytest

    assert float(result.suitability.score.mean()) == pytest.approx(0.0)


def test_trend_is_none_when_no_landsat_source():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    runner = _make_runner(source)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert result.trend is None


def test_trend_is_trend_result_when_landsat_source_provided():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    landsat = _ConstantImagerySource(-0.003)
    runner = _make_runner(source, landsat_source=landsat)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert isinstance(result.trend, TrendResult)


def test_trend_slope_is_dataarray():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    landsat = _ConstantImagerySource(-0.003)
    runner = _make_runner(source, landsat_source=landsat)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert isinstance(result.trend.slope, xr.DataArray)


def test_each_years_ndvi_comes_with_the_trend_when_the_source_has_it():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    years = xr.DataArray(
        np.zeros((1, 2, 4, 4)), dims=("correction", "year", "y", "x"), attrs={"harmonize": "none"}
    )
    result = _make_runner(source, landsat_source=_ConstantImagerySource(-0.003, years)).run(
        _PROFILE, REGION, TIME_RANGE
    )
    assert result.trend.yearly is years


def test_a_trend_without_its_years_still_loads():
    # A trend downloaded before December 26, 2026 has no yearly file: the sign rule
    # still reads it; the size and significance rules ask for the file.
    class _NoYearlyFile(_ConstantImagerySource):
        def fetch(self, variable, region, time_range):
            if variable == "ndvi_years":
                raise FileNotFoundError("landsat_ndvi_years_ethiopia.tif")
            return super().fetch(variable, region, time_range)

    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    result = _make_runner(source, landsat_source=_NoYearlyFile(-0.003)).run(
        _PROFILE, REGION, TIME_RANGE
    )
    assert result.trend.yearly is None
    assert float(result.trend.slope.mean()) == pytest.approx(-0.003)


def test_trend_slope_values_match_landsat_fetch():
    import pytest

    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    landsat = _ConstantImagerySource(-0.003)
    runner = _make_runner(source, landsat_source=landsat)
    result = runner.run(_PROFILE, REGION, TIME_RANGE)
    assert float(result.trend.slope.mean()) == pytest.approx(-0.003)


# ---------------------------------------------------------------------------
# GAEZ reference comparison
# ---------------------------------------------------------------------------

_GRID = {"y": [9.5, 8.5, 7.5, 6.5], "x": [35.5, 36.5, 37.5, 38.5]}


class _GriddedSource(ClimateDataSource):
    """Constant climate on a real lon/lat grid, so the GAEZ comparison can align by position."""

    def provenance(self) -> str:
        return "synthetic test climate"

    def __init__(self, values: dict[str, float]) -> None:
        self._values = values

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        return xr.DataArray(np.full((4, 4), self._values[variable]), dims=["y", "x"], coords=_GRID)


class _FakeGaezSource:
    def __init__(self, value: float) -> None:
        self._value = value
        self.calls: list[tuple[str, BoundingBox]] = []

    def fetch(self, crop_code: str, region: BoundingBox) -> xr.DataArray:
        self.calls.append((crop_code, region))
        return xr.DataArray(np.full((4, 4), self._value), dims=["y", "x"], coords=_GRID)


_OPTIMAL = {"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0}
_PROFILE_WITH_GAEZ = {**_PROFILE, "gaez_crop_code": "COF"}


def _make_gaez_runner(gaez_source):
    from groundshift.core.phases.describe import DescribePhaseRunner

    return DescribePhaseRunner(_GriddedSource(_OPTIMAL), PluginRegistry(), gaez_source=gaez_source)


def test_gaez_comparison_is_none_without_a_gaez_source():
    result = _make_gaez_runner(None).run(_PROFILE_WITH_GAEZ, REGION, TIME_RANGE)
    assert result.gaez_comparison is None


def test_gaez_comparison_is_none_when_the_crop_has_no_gaez_code():
    # e.g. wine grape: GAEZ v5 has no grape layer, so there is nothing to compare.
    gaez = _FakeGaezSource(0.5)
    result = _make_gaez_runner(gaez).run(_PROFILE, REGION, TIME_RANGE)
    assert result.gaez_comparison is None
    assert gaez.calls == []


def test_gaez_source_is_asked_for_the_profiles_crop_code_and_region():
    gaez = _FakeGaezSource(0.5)
    _make_gaez_runner(gaez).run(_PROFILE_WITH_GAEZ, REGION, TIME_RANGE)
    assert gaez.calls == [("COF", REGION)]


def test_gaez_comparison_compares_the_runs_suitability_with_gaez():
    # Optimal climate and no plugins score 1.0 everywhere; GAEZ says 0.25.
    from groundshift.models.gaez_comparison_result import GaezComparisonResult

    result = _make_gaez_runner(_FakeGaezSource(0.25)).run(_PROFILE_WITH_GAEZ, REGION, TIME_RANGE)
    assert isinstance(result.gaez_comparison, GaezComparisonResult)
    assert result.gaez_comparison.n_cells == 16
    assert result.gaez_comparison.mean_difference == pytest.approx(0.75)


# GAEZ's climate-only layer (agro-climatic constraints), beside its suitability index

_PROFILE_WITH_BOTH = {**_PROFILE_WITH_GAEZ, "gaez_climate_code": "COFA"}


def _make_two_reference_runner(gaez_source, climate_source):
    from groundshift.core.phases.describe import DescribePhaseRunner

    return DescribePhaseRunner(
        _GriddedSource(_OPTIMAL),
        PluginRegistry(),
        gaez_source=gaez_source,
        gaez_climate_source=climate_source,
    )


def test_the_climate_only_layer_is_compared_too_under_its_own_code():
    suitability, climate = _FakeGaezSource(0.25), _FakeGaezSource(0.75)
    result = _make_two_reference_runner(suitability, climate).run(
        _PROFILE_WITH_BOTH, REGION, TIME_RANGE
    )
    assert suitability.calls == [("COF", REGION)]
    assert climate.calls == [("COFA", REGION)]
    assert result.gaez_comparison.mean_difference == pytest.approx(0.75)
    assert result.gaez_climate_comparison.mean_difference == pytest.approx(0.25)


def test_no_climate_only_comparison_without_its_source_or_code():
    climate = _FakeGaezSource(0.75)
    without_source = _make_two_reference_runner(_FakeGaezSource(0.25), None)
    result = without_source.run(_PROFILE_WITH_BOTH, REGION, TIME_RANGE)
    assert result.gaez_climate_comparison is None
    without_code = _make_two_reference_runner(_FakeGaezSource(0.25), climate)
    result = without_code.run(_PROFILE_WITH_GAEZ, REGION, TIME_RANGE)
    assert result.gaez_climate_comparison is None
    assert climate.calls == []


def _zeroing_plugin(phases: list[str]):
    """A plugin that would set every cell to 0, for the phases it names."""
    from groundshift.models.layer_data import LayerData
    from groundshift.models.plugin_metadata import PluginMetadata
    from groundshift.models.suitability_modifier import SuitabilityModifier
    from groundshift.plugins.base import GroundshiftPlugin

    class _Zeroing(GroundshiftPlugin):
        @property
        def metadata(self) -> PluginMetadata:
            return PluginMetadata(
                plugin_id="zeroing",
                name="Zeroing",
                version="0.1.0",
                description="",
                author="Test",
                compatible_crops=["*"],
                data_sources=[],
                requires_network=False,
                phase_applicability=phases,
                threat_tier="existential",
            )

        def validate_config(self, crop_profile: dict) -> bool:
            return True

        def fetch_data(self, region, time_range) -> LayerData:
            return LayerData(
                "zeroing", region, time_range, xr.DataArray(np.zeros((4, 4))), {}, "zeros"
            )

        def score(self, layer_data, crop_profile) -> SuitabilityModifier:
            zeros = layer_data.data
            return SuitabilityModifier(
                plugin_id="zeroing",
                region=layer_data.region,
                factor_value=zeros,
                probability=xr.ones_like(zeros),
                confidence=xr.ones_like(zeros),
                metadata={"threat_tier": "existential"},
            )

        def describe(self, score) -> str:
            return ""

    return _Zeroing()


def test_the_describe_phase_runs_describe_plugins_only():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    for phases, expected in ((["predict"], 1.0), (["describe"], 0.0)):
        registry = PluginRegistry()
        registry.register(_zeroing_plugin(phases))
        result = _make_runner(source, registry).run(_PROFILE, REGION, TIME_RANGE)
        assert float(result.suitability.score.mean()) == pytest.approx(expected)
