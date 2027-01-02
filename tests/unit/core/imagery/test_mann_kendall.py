"""Mann-Kendall's trend test with Hamed and Rao's correction (core/imagery/mann_kendall.py)."""

import math

import numpy as np
import pytest

from groundshift.core.imagery.mann_kendall import (
    autocorrelation,
    average_ranks,
    mann_kendall,
    sen_slope,
    variance_factor,
)


class TestTheParts:
    def test_sen_slope_is_the_median_of_every_pairs_slope(self):
        # Pair slopes: 2, 0.5, 4/3, -1, 1, 3; median (1 + 4/3) / 2.
        years = np.array([0.0, 1, 2, 3])
        assert sen_slope(years, np.array([1.0, 3, 2, 5])) == pytest.approx(7 / 6)

    def test_sen_slope_reads_the_gap_between_years(self):
        assert sen_slope(np.array([2000.0, 2010]), np.array([0.2, 0.3])) == pytest.approx(0.01)

    def test_tied_values_share_the_mean_of_their_ranks(self):
        np.testing.assert_array_equal(average_ranks(np.array([3.0, 1, 3, 2])), [3.5, 1, 3.5, 2])

    def test_autocorrelation_takes_the_mean_once_and_divides_each_lag_by_n(self):
        # Centred -1.5, -0.5, 0.5, 1.5 (sum of squares 5): lag 1 sums 1.25, lag 2 -1.5.
        np.testing.assert_allclose(autocorrelation(np.array([1.0, 2, 3, 4])), [0.25, -0.3, -0.45])

    def test_a_constant_series_has_no_autocorrelation(self):
        np.testing.assert_array_equal(autocorrelation(np.full(5, 0.4)), [0, 0, 0, 0])


class TestTheVarianceFactor:
    # n = 10: lags count where |rho| > 1.96 / sqrt(10) = 0.62, and only lags 1-3.
    def test_significant_lags_up_to_three_widen_the_variance(self):
        rho = np.array([0.7, 0.1, -0.65, 0.5, 0, 0, 0, 0, 0])
        # 9*8*7*0.7 - 7*6*5*0.65 = 352.8 - 136.5 = 216.3; 1 + 2/720 * 216.3
        assert variance_factor(rho, 10) == pytest.approx(1 + 2 / 720 * 216.3)

    def test_a_lag_beyond_three_is_not_counted_however_large(self):
        rho = np.array([0, 0, 0, 0.9, 0, 0, 0, 0, 0])
        assert variance_factor(rho, 10) == 1

    def test_negative_autocorrelation_widens_it_too(self):
        # The paper's signed sum would narrow it (1 - 0.98), and can turn it negative.
        rho = np.array([-0.7, 0, 0, 0, 0, 0, 0, 0, 0])
        assert variance_factor(rho, 10) == pytest.approx(1 + 2 / 720 * 352.8)

    def test_lags_within_the_bound_are_left_out(self):
        assert variance_factor(np.array([0.6, -0.6, 0.6, 0, 0, 0, 0, 0, 0]), 10) == 1


class TestTheTest:
    def test_s_counts_rising_pairs_less_falling_ones_and_ties_count_nothing(self):
        assert mann_kendall(np.arange(3.0), np.array([1.0, 1, 2])).s == 2

    def test_ties_lower_the_variance_of_s(self):
        # 4*3*13 = 156, less one pair of ties 2*1*9 = 18, over 18.
        assert mann_kendall(np.arange(4.0), np.array([1.0, 1, 2, 3])).variance == pytest.approx(
            138 / 18
        )

    def test_z_is_corrected_for_continuity_and_p_is_two_sided(self):
        result = mann_kendall(np.arange(10.0), np.arange(10.0) * 2)
        assert result.s == 45
        assert result.factor == 1  # a straight line's residuals are all tied
        assert result.z == pytest.approx(44 / math.sqrt(125))
        # Twice the normal curve's area beyond z = 3.9355, by numerical integration.
        assert result.p == pytest.approx(8.30307e-5, rel=1e-5)

    def test_a_falling_series_has_a_negative_z(self):
        result = mann_kendall(np.arange(10.0), -np.arange(10.0))
        assert result.z == pytest.approx(-44 / math.sqrt(125))
        assert result.slope == pytest.approx(-1)

    def test_a_flat_series_has_no_trend(self):
        result = mann_kendall(np.arange(6.0), np.full(6, 0.5))
        assert (result.s, result.z, result.p) == (0, 0, 1)

    def test_years_without_a_value_are_left_out(self):
        years = np.arange(2000.0, 2006)
        values = np.array([0.1, np.nan, 0.3, 0.2, np.nan, 0.5])
        result = mann_kendall(years, values)
        expected = mann_kendall(years[[0, 2, 3, 5]], values[[0, 2, 3, 5]])
        assert result == expected
        assert result.years == 4

    def test_fewer_than_three_years_is_refused(self):
        with pytest.raises(ValueError, match="at least 3 years"):
            mann_kendall(np.arange(3.0), np.array([0.1, np.nan, 0.3]))


def _false_alarms(rho: float, trials: int = 1500) -> tuple[float, float]:
    """The share of trendless AR(1) series of 39 years that each test calls trended at
    5%: this test, and Mann-Kendall without the correction."""
    rng = np.random.default_rng(1)
    years = np.arange(1985.0, 2024)
    n = years.size
    plain_variance = n * (n - 1) * (2 * n + 5) / 18
    corrected = plain = 0
    for _ in range(trials):
        noise = rng.normal(size=n)
        series = np.empty(n)
        series[0] = noise[0]
        for t in range(1, n):
            series[t] = rho * series[t - 1] + noise[t]
        result = mann_kendall(years, series)
        corrected += result.p < 0.05
        z = (result.s - math.copysign(1, result.s)) / math.sqrt(plain_variance)
        plain += math.erfc(abs(z) / math.sqrt(2)) < 0.05
    return corrected / trials, plain / trials


class TestFalseAlarms:
    """Measured, not assumed: what the correction buys on series with no trend."""

    def test_without_autocorrelation_it_keeps_near_five_percent(self):
        corrected, _ = _false_alarms(0.0)
        assert corrected < 0.06

    def test_with_autocorrelation_it_raises_fewer_than_the_plain_test(self):
        corrected, plain = _false_alarms(0.6)
        assert corrected < plain - 0.05
