import numpy as np
import xarray as xr

from groundshift.core.opportunity.loss_zone_detector import LossZoneDetector
from groundshift.models.describe_result import DescribeResult
from groundshift.models.divergence_result import DivergenceResult
from groundshift.models.loss_zone import LossZoneResult
from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult


def _describe(current_scores) -> DescribeResult:
    score = xr.DataArray(np.array(current_scores, dtype=float))
    return DescribeResult(suitability=SuitabilityResult(score=score, confidence=score))


def _by_sign() -> LossZoneDetector:
    """The sign rule, which needs no yearly NDVI: it shows what every rule shares,
    judging each zone on its own cells."""
    return LossZoneDetector(trend_rule="sign")


def _prescribe(deltas) -> PrescribeResult:
    return PrescribeResult(
        change_projections=[
            ChangeProjection(
                scenario="ssp245",
                horizon_year=2040,
                delta=xr.DataArray(np.array(deltas, dtype=float)),
            )
        ]
    )


class TestLossZoneDetector:
    def test_returns_loss_zone_result(self):
        detector = LossZoneDetector()
        result = detector.detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert isinstance(result, LossZoneResult)

    def test_returns_one_zone_per_change_projection(self):
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[-0.3]]))),
                ChangeProjection("ssp585", 2100, xr.DataArray(np.array([[-0.4]]))),
            ]
        )
        result = LossZoneDetector().detect(_describe([[0.8]]), prescribe)
        assert len(result.zones) == 2

    def test_scenario_preserved_on_zone(self):
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert result.zones[0].scenario == "ssp245"

    def test_horizon_year_preserved_on_zone(self):
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert result.zones[0].horizon_year == 2040

    def test_mask_is_dataarray(self):
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert isinstance(result.zones[0].mask, xr.DataArray)

    def test_cell_above_current_threshold_and_below_delta_threshold_is_true(self):
        # current=0.8 (above 0.3 default), delta=-0.5 (below -0.1 default) → loss zone
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert bool(result.zones[0].mask.values[0, 0]) is True

    def test_cell_already_low_suitability_is_false(self):
        # current=0.1 (below threshold) → not a loss zone
        result = LossZoneDetector().detect(_describe([[0.1]]), _prescribe([[-0.5]]))
        assert bool(result.zones[0].mask.values[0, 0]) is False

    def test_cell_with_insufficient_negative_delta_is_false(self):
        # current=0.8 but delta=-0.05 (above -0.1 default) → not enough loss
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.05]]))
        assert bool(result.zones[0].mask.values[0, 0]) is False

    def test_cell_with_positive_delta_is_false(self):
        # current=0.8 but gaining viability → not a loss zone
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[0.2]]))
        assert bool(result.zones[0].mask.values[0, 0]) is False

    def test_confidence_is_low_for_single_signal(self):
        result = LossZoneDetector().detect(_describe([[0.8]]), _prescribe([[-0.5]]))
        assert result.zones[0].confidence == "low"

    def test_confidence_is_medium_where_the_zones_own_cells_are_browning(self):
        # The zone is the first cell; the region's median trend is greening.
        d = _describe([[0.8, 0.1, 0.1, 0.1, 0.1]])
        d.trend = TrendResult(slope=xr.DataArray(np.array([[-0.003, 0.01, 0.01, 0.01, 0.01]])))
        result = _by_sign().detect(d, _prescribe([[-0.5, 0, 0, 0, 0]]))
        assert result.zones[0].confidence == "medium"

    def test_confidence_stays_low_where_the_zones_own_cells_are_greening(self):
        # The region's median trend is browning; the zone's cells are not.
        d = _describe([[0.8, 0.1, 0.1, 0.1, 0.1]])
        d.trend = TrendResult(slope=xr.DataArray(np.array([[0.003, -0.01, -0.01, -0.01, -0.01]])))
        result = _by_sign().detect(d, _prescribe([[-0.5, 0, 0, 0, 0]]))
        assert result.zones[0].confidence == "low"

    def test_each_zone_is_judged_on_its_own_cells(self):
        d = _describe([[0.8, 0.8]])
        d.trend = TrendResult(slope=xr.DataArray(np.array([[-0.003, 0.003]])))
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[-0.5, 0.0]]))),
                ChangeProjection("ssp585", 2040, xr.DataArray(np.array([[0.0, -0.5]]))),
            ]
        )
        result = _by_sign().detect(d, prescribe)
        assert [z.confidence for z in result.zones] == ["medium", "low"]

    def test_sentinel2_divergence_does_not_count(self):
        # Score minus (NDVI + 1) / 2 is negative wherever a crop scores low, so its
        # median was negative for every crop over Ethiopia (December 2026): a loss
        # zone could never count it. It is counted for neither.
        d = _describe([[0.8]])
        d.divergence = DivergenceResult(surface=xr.DataArray(np.array([[0.5]])))
        assert _by_sign().detect(d, _prescribe([[-0.5]])).zones[0].confidence == "low"
        d.trend = TrendResult(slope=xr.DataArray(np.array([[-0.003]])))
        assert _by_sign().detect(d, _prescribe([[-0.5]])).zones[0].confidence == "medium"

    def test_a_zone_without_cells_or_without_a_trend_in_them_is_low(self):
        d = _describe([[0.8, 0.8]])
        d.trend = TrendResult(slope=xr.DataArray(np.array([[np.nan, -0.003]])))
        assert _by_sign().detect(d, _prescribe([[0.0, 0.0]])).zones[0].confidence == "low"
        assert _by_sign().detect(d, _prescribe([[-0.5, 0.0]])).zones[0].confidence == "low"

    def test_a_finer_trend_is_averaged_onto_the_score_cells(self):
        # Score cells 0.2 degrees across; the trend's 0.1. The zone is the north-west
        # cell, whose four trend cells average -0.001; every other trend cell is
        # +0.01, so the region's median points the other way.
        score = xr.DataArray(
            np.array([[0.8, 0.1], [0.1, 0.1]]),
            dims=("y", "x"),
            coords={"y": [9.9, 9.7], "x": [38.1, 38.3]},
        )
        d = DescribeResult(suitability=SuitabilityResult(score=score, confidence=score))
        slope = np.full((4, 4), +0.01)
        slope[:2, :2] = [[-0.004, 0.002], [-0.004, 0.002]]
        d.trend = TrendResult(
            slope=xr.DataArray(
                slope,
                dims=("y", "x"),
                coords={"y": [9.95, 9.85, 9.75, 9.65], "x": [38.05, 38.15, 38.25, 38.35]},
            )
        )
        delta = xr.DataArray(
            np.array([[-0.5, 0.0], [0.0, 0.0]]), dims=("y", "x"), coords=score.coords
        )
        prescribe = PrescribeResult(change_projections=[ChangeProjection("ssp245", 2040, delta)])
        assert _by_sign().detect(d, prescribe).zones[0].confidence == "medium"

    def test_custom_current_threshold_respected(self):
        # current=0.2 — below default 0.3 but above custom 0.15 → should detect
        detector = LossZoneDetector(current_threshold=0.15)
        result = detector.detect(_describe([[0.2]]), _prescribe([[-0.5]]))
        assert bool(result.zones[0].mask.values[0, 0]) is True

    def test_custom_delta_threshold_respected(self):
        # delta=-0.05 — above default -0.1 but below custom -0.04 → should detect
        detector = LossZoneDetector(delta_threshold=0.04)
        result = detector.detect(_describe([[0.8]]), _prescribe([[-0.05]]))
        assert bool(result.zones[0].mask.values[0, 0]) is True

    def test_spatial_mask_correct_across_multiple_cells(self):
        # 2x2 grid: only (0,0) qualifies as a loss zone
        current = [[0.8, 0.1], [0.8, 0.8]]
        delta = [[-0.5, -0.5], [-0.05, 0.2]]
        result = LossZoneDetector().detect(_describe(current), _prescribe(delta))
        mask = result.zones[0].mask.values
        assert mask[0, 0] is np.bool_(True)
        assert mask[0, 1] is np.bool_(False)  # current too low
        assert mask[1, 0] is np.bool_(False)  # delta not severe enough
        assert mask[1, 1] is np.bool_(False)  # positive delta


class TestDefinition:
    """The rule in words, for anyone reading a zone layer outside Groundshift."""

    def test_says_the_rule_with_the_thresholds_in_use(self):
        assert LossZoneDetector().definition == (
            "suitability now 0.3 or more and falling by more than 0.1"
        )

    def test_follows_the_thresholds_it_was_given(self):
        assert LossZoneDetector(current_threshold=0.25, delta_threshold=0.15).definition == (
            "suitability now 0.25 or more and falling by more than 0.15"
        )


def _yearly(series_by_cell, shape) -> xr.DataArray:
    """Each year's NDVI under the region's correction, (correction, year, y, x), from
    {(row, col): 20 yearly values}; other cells flat."""
    years = np.arange(2000, 2020)
    out = np.full((1, years.size, *shape), 0.3)
    for (row, col), values in series_by_cell.items():
        out[0, :, row, col] = values
    return xr.DataArray(
        out,
        dims=("correction", "year", "y", "x"),
        coords={"correction": ["region"], "year": years},
        attrs={"harmonize": "region"},
    )


# Falling a little most years but rising as often: browning by its sign, not by
# Mann-Kendall's test.
_NOISY = 0.8 - np.array(
    [0.41, 0.38, 0.43, 0.40, 0.37, 0.42, 0.39, 0.44, 0.36, 0.41,
     0.40, 0.43, 0.38, 0.42, 0.37, 0.39, 0.44, 0.36, 0.41, 0.40]
)  # fmt: skip


def _on_yx(prescribe: PrescribeResult) -> PrescribeResult:
    """The same change with y/x dims, as the score's in TestTheTrendRule."""
    for proj in prescribe.change_projections:
        proj.delta = proj.delta.rename(dim_0="y", dim_1="x")
    return prescribe


class TestTheTrendRule:
    def _describe(self):
        score = xr.DataArray(np.array([[0.9, 0.1]]), dims=("y", "x"))
        d = DescribeResult(suitability=SuitabilityResult(score=score, confidence=score))
        d.trend = TrendResult(
            slope=xr.DataArray(np.array([[-0.003, 0.01]]), dims=("y", "x")),
            yearly=_yearly({(0, 0): _NOISY}, (1, 2)),
        )
        return d

    def test_by_default_the_test_decides(self):
        # The zone's cell points its way by its sign but not by Mann-Kendall's test.
        result = LossZoneDetector().detect(self._describe(), _on_yx(_prescribe([[-0.5, 0]])))
        assert result.zones[0].confidence == "low"
        assert result.zones[0].trend.test.p > 0.5

    def test_another_rule_can_be_chosen(self):
        detector = LossZoneDetector(trend_rule="sign")
        result = detector.detect(self._describe(), _on_yx(_prescribe([[-0.5, 0]])))
        assert result.zones[0].confidence == "medium"

    def test_the_zone_carries_what_its_cells_show(self):
        result = LossZoneDetector().detect(self._describe(), _on_yx(_prescribe([[-0.5, 0]])))
        assert result.zones[0].trend.slope == -0.003

    def test_without_a_trend_the_zone_carries_none(self):
        result = LossZoneDetector().detect(_describe([[0.9]]), _prescribe([[-0.5]]))
        assert result.zones[0].trend is None

    def test_an_unknown_rule_is_refused_at_once(self):
        import pytest

        with pytest.raises(ValueError, match="sign, size, significance or both"):
            LossZoneDetector(trend_rule="median")
