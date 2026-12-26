"""Whether a yearly series has a trend: Mann-Kendall's test, with Hamed and Rao's
correction for autocorrelation, and Sen's slope.

Mann-Kendall (Mann 1945, Econometrica 13:245-259; Kendall 1975, Rank Correlation
Methods, 4th ed.) counts every later-minus-earlier pair that rises, less those that
fall (S), and asks whether S is further from 0 than chance would put it. It reads
signs, not sizes, so one smoky or drought year cannot carry it. It assumes the
years are independent; years that follow each other (a wet run, slow regrowth)
look more trended than they are. Hamed and Rao (1998, Journal of Hydrology
204:182-196, doi:10.1016/S0022-1694(97)00125-X) widen S's variance by the series'
own autocorrelation: of the ranks of the series less its Sen slope, at each lag
whose autocorrelation is beyond 1.96 / sqrt(n).

Two departures from the paper, each measured on 39-year series with no trend
(scripts/check_trend_rules.py --simulate, December 2026):
- Only lags 1 to 3 count, as the R package modifiedmk's mmkh3lag does, after
  Rao, Hamed & Chen (2003), Nonstationarities in Hydrologic and Environmental Time
  Series. With every lag, chance correlations at long lags enter the sum.
- The sum's absolute value widens the variance, as the Python package
  pymannkendall (1.4.2) does: the paper's signed sum (modifiedmk's mmkh) narrows
  it for negative autocorrelation, which raised false alarms to 8% on series with
  no autocorrelation at all and turned the variance negative in 1% of them.
Even so, no version keeps to 5% once the years are autocorrelated: with a lag-1
autocorrelation of 0.6 this test calls 17% of trendless series trended, the
uncorrected test 30% (3,000 series each).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# The two-sided 5% point of the normal distribution: Hamed and Rao's bound on a
# significant autocorrelation, 1.96 / sqrt(n) (modifiedmk's default ci = 0.95).
_Z_975 = 1.959963984540054
_MAX_LAG = 3


@dataclass(frozen=True)
class TrendTest:
    """A series' test: S; its variance before the correction; Hamed and Rao's
    factor n/n*; Z and its two-sided p under the corrected variance; Sen's slope
    (per year); and the number of years tested."""

    s: int
    variance: float
    factor: float
    z: float
    p: float
    slope: float
    years: int


def sen_slope(years: np.ndarray, values: np.ndarray) -> float:
    """The median of every pair's slope (Sen 1968, JASA 63:1379-1389), per year."""
    i, j = np.triu_indices(len(values), k=1)
    return float(np.median((values[j] - values[i]) / (years[j] - years[i])))


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1; tied values share the mean of their ranks."""
    order = np.argsort(values, kind="stable")
    in_order = values[order]
    ranks = np.empty(len(values))
    start = 0
    for end in range(1, len(values) + 1):
        if end == len(values) or in_order[end] != in_order[start]:
            ranks[order[start:end]] = (start + end + 1) / 2
            start = end
    return ranks


def autocorrelation(values: np.ndarray) -> np.ndarray:
    """Autocorrelation at lags 1 to n - 1, the mean taken once and each lag's sum
    divided by the whole sum of squares (as R's acf). All 0 for a constant series."""
    centred = values - values.mean()
    total = float(centred @ centred)
    if total == 0:
        return np.zeros(len(values) - 1)
    return np.array([float(centred[:-k] @ centred[k:]) / total for k in range(1, len(values))])


def variance_factor(rho: np.ndarray, n: int) -> float:
    """Hamed and Rao's n/n*: 1 + 2 / (n(n-1)(n-2)) times the absolute sum, over lags
    1 to 3 whose autocorrelation is beyond 1.96 / sqrt(n), of (n-k)(n-k-1)(n-k-2) rho_k."""
    k = np.arange(1, len(rho) + 1)
    counted = (np.abs(rho) > _Z_975 / math.sqrt(n)) & (k <= _MAX_LAG)
    total = float(((n - k) * (n - k - 1) * (n - k - 2) * np.where(counted, rho, 0.0)).sum())
    return 1 + 2 / (n * (n - 1) * (n - 2)) * abs(total)


def mann_kendall(years: np.ndarray, values: np.ndarray) -> TrendTest:
    """The test of values against years; a year without a value (NaN) is left out.
    Raises ValueError with fewer than 3 years left."""
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    seen = np.isfinite(values)
    years, values = years[seen], values[seen]
    n = len(values)
    if n < 3:
        raise ValueError(f"a trend test needs at least 3 years with a value, not {n}")

    i, j = np.triu_indices(n, k=1)
    s = int(np.sign(values[j] - values[i]).sum())
    _, ties = np.unique(values, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - float((ties * (ties - 1) * (2 * ties + 5)).sum())) / 18

    slope = sen_slope(years, values)
    # Detrended on the years themselves (modifiedmk counts 1..n: the same ranks
    # for consecutive years; ours keeps a missing year's place in the line).
    factor = variance_factor(autocorrelation(average_ranks(values - slope * years)), n)
    z = 0.0 if s == 0 else (s - math.copysign(1, s)) / math.sqrt(variance * factor)
    p = math.erfc(abs(z) / math.sqrt(2))
    return TrendTest(s=s, variance=variance, factor=factor, z=z, p=p, slope=slope, years=n)
