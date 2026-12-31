"""Whether a zone's own Landsat trend points its way: the rules of zone confidence's
second signal, offered as choices (prescribe's --trend-rule), since nobody knows
yet which one the ground bears out (docs/ARCHITECTURE.md, "Zone confidence").

- sign: the median of the per-cell trends on the zone's cells points the zone's
  way. Half of all zones would pass by chance with no trend at all.
- size: that median also exceeds a floor, how far the sensor corrections alone move
  the zone's trend: the gap between the medians under the region's own fit and
  under Roy et al. (2016)'s line (scripts/ingest/download_landsat.py
  --harmonize). A trend smaller than the choice of correction cannot be told from
  it. A Groundshift choice; no source sets a size for it.
- significance: the zone's yearly series passes Mann-Kendall's test with Hamed and
  Rao's correction (core/imagery/mann_kendall.py) at alpha (5% by default, the
  usual level, a Groundshift choice), pointing the zone's way. The series is each
  year's median, over the zone's cells, of each cell's NDVI less the cell's own
  mean, so a cell that drops out of some years cannot make a trend.
- both: size and significance.

The default is significance (DEFAULT_TREND_RULE).

Every map is put on the score's cells first (core/grid.py on_grid).
scripts/check_trend_rules.py measures each rule on real zones: how often it says
"agrees" with the years shuffled (chance), and whether its answer survives a
change of sensor correction.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import xarray as xr

from groundshift.core.grid import on_grid, require_same_grid
from groundshift.core.imagery.mann_kendall import mann_kendall
from groundshift.core.imagery.trend import ols_slope
from groundshift.models.describe_result import DescribeResult
from groundshift.models.zone_trend import ZoneTrend

TREND_RULES = ("sign", "size", "significance", "both")
# The only rule whose chance rate holds where it is set: on shuffled years, over
# Ethiopia's 78 zones of seven crops, sign agreed in 47.6-52.9% of them and the test
# in 1.2-3.5% (scripts/check_trend_rules.py, December 26, 2026). A Groundshift
# choice; no source sets one, and observations from the ground may overturn it.
DEFAULT_TREND_RULE = "significance"
ALPHA = 0.05
# The size rule's floor: the region's own fit against Roy et al.'s published line.
FLOOR_BETWEEN = ("region", "roy2016")
_NEEDS_YEARS = ("size", "significance", "both")
_NEEDS_FLOOR = ("size", "both")


def _median(layer: xr.DataArray, mask: xr.DataArray) -> float | None:
    values = np.asarray(layer.values)[np.asarray(mask.values, dtype=bool)]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


class ZoneJudge:
    """Judges zones of one describe result by one rule, computing each map once.

    Raises ValueError for an unknown rule, and, when the result has a Landsat trend,
    for a rule its download cannot serve: size, significance and both read each
    year's NDVI (landsat_ndvi_years_{region}.tif), and size and both the region's
    own fit and Roy et al.'s line among its corrections.
    """

    def __init__(
        self,
        describe_result: DescribeResult,
        rule: str = DEFAULT_TREND_RULE,
        alpha: float = ALPHA,
        *,
        _order: np.ndarray | None = None,
        _floors: ZoneJudge | None = None,
    ) -> None:
        if rule not in TREND_RULES:
            raise ValueError(f"the trend rule is sign, size, significance or both, not {rule!r}")
        self._result = describe_result
        self._trend = describe_result.trend
        self._score = describe_result.suitability.score
        self.rule, self.alpha = rule, alpha
        self._order, self._floors = _order, _floors
        if self._trend is None:
            return
        yearly = self._trend.yearly
        if rule in _NEEDS_YEARS and yearly is None:
            raise ValueError(
                f"the {rule} rule reads each year's NDVI, which this Landsat download has "
                "not kept: run python scripts/ingest/download_landsat.py again (it rebuilds "
                "from the kept years without reading them again)"
            )
        if rule in _NEEDS_FLOOR:
            lacking = [c for c in FLOOR_BETWEEN if c not in list(yearly.correction.values)]
            if lacking:
                raise ValueError(
                    f"the {rule} rule's floor is the gap between the region's own fit and Roy "
                    f"et al.'s line, and this download has no {', '.join(lacking)} correction "
                    "(its yearly file's sensors_region tag says why)"
                )

    @property
    def harmonize(self) -> str | None:
        """The sensor correction the trend was fitted under."""
        if self._trend is None or self._trend.yearly is None:
            return None
        return self._trend.yearly.attrs.get("harmonize")

    def shuffled(self, order: np.ndarray) -> ZoneJudge:
        """The same judge with each cell's years taken in order (a permutation of
        their indices): no trend left but chance. Floors stay the real ones, a fact
        of the processing, not of the years."""
        return ZoneJudge(self._result, self.rule, self.alpha, _order=order, _floors=self)

    def evidence(self, mask: xr.DataArray, correction: str | None = None) -> ZoneTrend:
        """The zone's trend, under the trend's own correction or the one named (which
        needs the yearly file: Raises ValueError without it)."""
        if self._trend is None:
            return ZoneTrend(None, None, None)
        if correction is not None and self._trend.yearly is None:
            raise ValueError(f"judging under the {correction} correction needs the yearly file")
        correction = correction or self.harmonize
        slope = _median(self._slope(correction), mask)
        floor = test = None
        if self._trend.yearly is not None:
            floor = (self._floors or self)._floor(mask)
            series = self._anomalies(correction)
            per_year = np.asarray(series.values)[:, np.asarray(mask.values, dtype=bool)]
            seen = np.isfinite(per_year).any(axis=1)
            values = np.full(per_year.shape[0], np.nan)
            values[seen] = np.nanmedian(per_year[seen], axis=1)
            if np.isfinite(values).sum() >= 3:
                test = mann_kendall(series.year.values, values)
        return ZoneTrend(slope=slope, floor=floor, test=test)

    def agrees(self, evidence: ZoneTrend, direction: int) -> bool:
        """Whether, by the rule, the zone's trend points direction (1 or -1)."""
        by_sign = evidence.slope is not None and np.sign(evidence.slope) == direction
        if self.rule == "sign":
            return bool(by_sign)
        by_size = by_sign and evidence.floor is not None and abs(evidence.slope) > evidence.floor
        by_test = (
            evidence.test is not None
            and evidence.test.p < self.alpha
            and np.sign(evidence.test.z) == direction
        )
        return bool(
            {"size": by_size, "significance": by_test, "both": by_size and by_test}[self.rule]
        )

    def _years(self, correction: str) -> xr.DataArray:
        """The correction's yearly NDVI, (year, y, x), its years in this judge's order."""
        years = self._trend.yearly.sel(correction=correction, drop=True)
        if self._order is not None:
            years = years.isel(year=self._order).assign_coords(year=years.year.values)
        return years

    def _slope(self, correction: str | None) -> xr.DataArray:
        """The per-cell trend on the score's cells: the trend file's own for its
        correction and real years, else fitted on the yearly NDVI."""
        if self._trend.yearly is None or (correction == self.harmonize and self._order is None):
            return self._trend_on_score
        return self._fitted(correction)

    @cached_property
    def _trend_on_score(self) -> xr.DataArray:
        return self._on_score(self._trend.slope)

    def _fitted(self, correction: str) -> xr.DataArray:
        if correction not in self._maps["fitted"]:
            slope = ols_slope(self._years(correction).rename(year="time"))
            self._maps["fitted"][correction] = self._on_score(slope)
        return self._maps["fitted"][correction]

    def _floor(self, mask: xr.DataArray) -> float | None:
        if not set(FLOOR_BETWEEN) <= set(self._trend.yearly.correction.values.tolist()):
            return None
        own, roy = (_median(self._fitted(c), mask) for c in FLOOR_BETWEEN)
        return None if own is None or roy is None else abs(own - roy)

    def _anomalies(self, correction: str) -> xr.DataArray:
        """Each cell's yearly NDVI less its own mean, on the score's cells. Shuffled,
        the real anomalies reordered: putting years on the cells and shuffling them
        commute, and a cell's mean does not depend on the order."""
        if correction not in self._maps["anomalies"]:
            if self._floors is not None:
                real = self._floors._anomalies(correction)
                anomalies = real.isel(year=self._order).assign_coords(year=real.year.values)
            else:
                years = self._on_score(self._years(correction).rename(year="band"))
                years = years.rename(band="year")
                anomalies = years - years.mean(dim="year")
            self._maps["anomalies"][correction] = anomalies
        return self._maps["anomalies"][correction]

    @cached_property
    def _maps(self) -> dict[str, dict[str, xr.DataArray]]:
        return {"fitted": {}, "anomalies": {}}

    def _on_score(self, layer: xr.DataArray) -> xr.DataArray:
        placed = on_grid(layer, self._score)
        require_same_grid(self._score, placed, what="The score and the Landsat trend")
        return placed
