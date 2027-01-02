"""How a zone's own Landsat trend is judged (core/opportunity/trend_rules.py)."""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.imagery.trend import ols_slope
from groundshift.core.opportunity.trend_rules import DEFAULT_TREND_RULE, TREND_RULES, ZoneJudge
from groundshift.core.opportunity.zone_confidence import GAINING, LOSING
from groundshift.models.describe_result import DescribeResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult

YEARS = np.arange(2000, 2020)
Y, X = np.array([10.5, 9.5]), np.array([35.5, 36.5])
ZONE = xr.DataArray(
    np.array([[True, True], [False, False]]), dims=("y", "x"), coords={"y": Y, "x": X}
)


def _cells(series_by_cell) -> np.ndarray:
    """(year, y, x) from {(row, col): yearly values}; other cells flat at 0.3."""
    out = np.full((YEARS.size, Y.size, X.size), 0.3)
    for (row, col), values in series_by_cell.items():
        out[:, row, col] = values
    return out


def _describe(corrections: dict[str, np.ndarray] | None, slope=None) -> DescribeResult:
    """A describe result on 1-degree cells, its trend's yearly NDVI by correction
    (each (year, y, x)) and its slope the first correction's, unless given."""
    score = xr.DataArray(np.full((Y.size, X.size), 0.5), dims=("y", "x"), coords={"y": Y, "x": X})
    yearly = None
    if corrections is not None:
        yearly = xr.DataArray(
            np.stack(list(corrections.values())),
            dims=("correction", "year", "y", "x"),
            coords={"correction": list(corrections), "year": YEARS, "y": Y, "x": X},
            attrs={"harmonize": next(iter(corrections))},
        )
        if slope is None:
            first = yearly.isel(correction=0, drop=True).rename(year="time")
            slope = ols_slope(first)
    return DescribeResult(
        suitability=SuitabilityResult(score=score, confidence=score),
        trend=TrendResult(slope=slope, yearly=yearly),
    )


def _rising(per_year: float, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.4 + per_year * (YEARS - YEARS[0]) + noise * rng.normal(size=YEARS.size)


# A series with no trend: the same values, shuffled once (S = 4 of a possible 190).
_FLAT = np.array(
    [0.41, 0.38, 0.43, 0.40, 0.37, 0.42, 0.39, 0.44, 0.36, 0.41,
     0.40, 0.43, 0.38, 0.42, 0.37, 0.39, 0.44, 0.36, 0.41, 0.40]
)  # fmt: skip


class TestTheRules:
    def test_the_rules_offered(self):
        assert TREND_RULES == ("sign", "size", "significance", "both")

    def test_an_unknown_rule_is_refused(self):
        with pytest.raises(ValueError, match="sign, size, significance or both"):
            ZoneJudge(_describe(None, slope=xr.DataArray(np.zeros((2, 2)))), rule="median")

    def test_the_default_is_the_test(self):
        # On shuffled years sign agreed in about half of Ethiopia's zones, the test in
        # 1.2-3.5% (scripts/check_trend_rules.py, December 26, 2026).
        assert DEFAULT_TREND_RULE == "significance"
        assert ZoneJudge(_describe({"region": _cells({})})).rule == "significance"

    def test_the_default_needs_each_years_ndvi(self):
        slope = xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), coords={"y": Y, "x": X})
        with pytest.raises(ValueError, match="download_landsat.py"):
            ZoneJudge(_describe(None, slope=slope))


class TestSign:
    def test_the_median_slope_on_the_zones_cells_pointing_its_way_agrees(self):
        slope = xr.DataArray(
            np.array([[0.001, 0.003], [-0.01, -0.01]]), dims=("y", "x"), coords={"y": Y, "x": X}
        )
        judge = ZoneJudge(_describe(None, slope=slope), rule="sign")
        evidence = judge.evidence(ZONE)
        assert evidence.slope == pytest.approx(0.002)
        assert judge.agrees(evidence, GAINING)
        assert not judge.agrees(evidence, LOSING)

    def test_it_needs_no_yearly_file(self):
        slope = xr.DataArray(np.full((2, 2), 0.001), dims=("y", "x"), coords={"y": Y, "x": X})
        judge = ZoneJudge(_describe(None, slope=slope), rule="sign")
        assert judge.evidence(ZONE).test is None


class TestSize:
    # Region's correction greens the zone by 0.002 a year, Roy et al.'s by 0.0015:
    # the floor is the 0.0005 between them.
    def _judge(self, chosen_per_year):
        corrections = {
            "region": _cells({(0, 0): _rising(chosen_per_year), (0, 1): _rising(chosen_per_year)}),
            "roy2016": _cells(
                {
                    (0, 0): _rising(chosen_per_year - 0.0005),
                    (0, 1): _rising(chosen_per_year - 0.0005),
                }
            ),
            "none": _cells({}),
        }
        return ZoneJudge(_describe(corrections), rule="size")

    def test_the_floor_is_how_far_the_two_corrections_move_the_zones_trend(self):
        assert self._judge(0.002).evidence(ZONE).floor == pytest.approx(0.0005)

    def test_a_trend_beyond_the_floor_agrees(self):
        judge = self._judge(0.002)
        assert judge.agrees(judge.evidence(ZONE), GAINING)

    def test_a_trend_within_the_floor_does_not_though_its_sign_does(self):
        judge = self._judge(0.0004)
        evidence = judge.evidence(ZONE)
        assert evidence.slope > 0
        assert not judge.agrees(evidence, GAINING)

    def test_without_the_yearly_file_it_says_how_to_make_it(self):
        slope = xr.DataArray(np.full((2, 2), 0.001), dims=("y", "x"), coords={"y": Y, "x": X})
        with pytest.raises(ValueError, match="download_landsat.py"):
            ZoneJudge(_describe(None, slope=slope), rule="size")

    def test_without_the_regions_own_fit_it_says_why_it_cannot_judge(self):
        corrections = {"roy2016": _cells({}), "none": _cells({})}
        with pytest.raises(ValueError, match="region"):
            ZoneJudge(_describe(corrections), rule="size")


class TestSignificance:
    def test_a_steady_rise_through_noise_agrees_with_a_gain(self):
        series = _rising(0.004, noise=0.01)
        judge = ZoneJudge(
            _describe({"region": _cells({(0, 0): series, (0, 1): series})}), rule="significance"
        )
        evidence = judge.evidence(ZONE)
        assert evidence.test.p < 0.05
        assert judge.agrees(evidence, GAINING)
        assert not judge.agrees(evidence, LOSING)

    def test_a_series_without_a_trend_does_not_agree_with_either(self):
        judge = ZoneJudge(
            _describe({"region": _cells({(0, 0): _FLAT, (0, 1): _FLAT})}), rule="significance"
        )
        evidence = judge.evidence(ZONE)
        assert evidence.test.p > 0.5
        assert not judge.agrees(evidence, GAINING)
        assert not judge.agrees(evidence, LOSING)

    def test_the_level_is_a_choice(self):
        series = _rising(0.002, noise=0.012, seed=37)
        describe = _describe({"region": _cells({(0, 0): series, (0, 1): series})})
        p = ZoneJudge(describe, rule="significance").evidence(ZONE).test.p
        assert 0.01 < p < 0.05  # the seeded series sits between the two levels
        assert ZoneJudge(describe, rule="significance", alpha=0.05).agrees(
            ZoneJudge(describe, rule="significance").evidence(ZONE), GAINING
        )
        strict = ZoneJudge(describe, rule="significance", alpha=0.01)
        assert not strict.agrees(strict.evidence(ZONE), GAINING)

    def test_a_cell_seen_only_early_does_not_make_a_trend(self):
        # A green cell seen 2000-2009 only, beside a flat dry one: the zone's median
        # NDVI falls when it drops out, but neither cell changed. Each cell is read
        # against its own mean.
        green = np.where(YEARS < 2010, 0.7, np.nan)
        judge = ZoneJudge(
            _describe({"region": _cells({(0, 0): green, (0, 1): _FLAT - 0.2})}), rule="significance"
        )
        assert judge.evidence(ZONE).test.p > 0.5


class TestBoth:
    def test_it_needs_the_size_and_the_significance(self):
        steady = _rising(0.004, noise=0.002)
        small = _rising(0.0004, noise=0.0001)
        corrections = {
            "region": _cells({(0, 0): small, (0, 1): small}),
            "roy2016": _cells(
                {
                    (0, 0): small - 0.0005 * (YEARS - YEARS[0]),
                    (0, 1): small - 0.0005 * (YEARS - YEARS[0]),
                }
            ),
        }
        judge = ZoneJudge(_describe(corrections), rule="both")
        evidence = judge.evidence(ZONE)
        assert evidence.test.p < 0.05  # significant, but within the floor
        assert not judge.agrees(evidence, GAINING)
        less = steady - 0.0005 * (YEARS - YEARS[0])
        corrections = {
            "region": _cells({(0, 0): steady, (0, 1): steady}),
            "roy2016": _cells({(0, 0): less, (0, 1): less}),
        }
        judge = ZoneJudge(_describe(corrections), rule="both")
        assert judge.agrees(judge.evidence(ZONE), GAINING)


class TestTheYardsticks:
    def _describe(self):
        return _describe(
            {
                "region": _cells({(0, 0): _rising(0.004), (0, 1): _rising(0.004)}),
                "roy2016": _cells({(0, 0): _rising(0.003), (0, 1): _rising(0.003)}),
                "none": _cells({(0, 0): _rising(-0.001), (0, 1): _rising(-0.001)}),
            }
        )

    def test_a_zone_can_be_judged_under_another_correction(self):
        judge = ZoneJudge(self._describe(), rule="sign")
        assert judge.evidence(ZONE, correction="none").slope == pytest.approx(-0.001)
        assert judge.evidence(ZONE).slope == pytest.approx(0.004)

    def test_shuffled_years_keep_the_real_floor(self):
        judge = ZoneJudge(self._describe(), rule="size")
        order = np.random.default_rng(0).permutation(YEARS.size)
        shuffled = judge.shuffled(order)
        assert shuffled.evidence(ZONE).floor == pytest.approx(judge.evidence(ZONE).floor)
        expected = np.polyfit(YEARS, _rising(0.004)[order], 1)[0]
        assert shuffled.evidence(ZONE).slope == pytest.approx(expected)

    def test_shuffled_years_are_tested_in_their_new_order(self):
        from groundshift.core.imagery.mann_kendall import mann_kendall

        judge = ZoneJudge(self._describe(), rule="significance")
        order = np.random.default_rng(1).permutation(YEARS.size)
        assert judge.evidence(ZONE).test.s == 190  # a steady rise: every pair rises
        shuffled = judge.shuffled(order).evidence(ZONE).test
        assert shuffled.s == mann_kendall(YEARS, _rising(0.004)[order]).s


def test_another_correction_cannot_be_judged_without_the_yearly_file():
    slope = xr.DataArray(np.full((Y.size, X.size), 0.001), dims=("y", "x"), coords={"y": Y, "x": X})
    judge = ZoneJudge(_describe(None, slope=slope), "sign", 0.05)
    with pytest.raises(ValueError, match="roy correction needs the yearly file"):
        judge.evidence(slope > 0, correction="roy")
