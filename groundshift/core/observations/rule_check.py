"""Each trend rule read against what people on the ground saw.

A vegetation record (greening, browning or vegetation_unchanged; see
field_observations.py) is judged as a zone would be (core/opportunity/
trend_rules.py), on the Landsat cells whose centres fall in its box. Only the
record's own years are read: the yearly NDVI is cut to them and the trend fitted
on them. A rule's verdict is "greening" where it agrees with a rise, "browning"
where it agrees with a fall, and "no trend" otherwise.

The record is read on the Landsat download's own 0.1° cells, not a crop's score
grid. A record is about vegetation, not a crop. Also, a box as small as the
format allows always holds a 0.1° cell centre but may hold no 10′ one.

A record is not judged, and says why, in three cases:
- it is about a crop (crop records are for the zones);
- its years hold fewer than MIN_YEARS Landsat years;
- its box holds no cell seen in those years.

Given monthly rain, the rules judge RESTREND's residuals instead
(core/imagery/restrend.py): each cell's NDVI less what its rain explains, the rain
fitted over the record's own years too. Only the cells whose NDVI rises
significantly with rain are read; a record with none is not judged either.

MIN_YEARS, ten, is a Groundshift choice, and no source sets it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from groundshift.core.imagery.restrend import (
    FALLS,
    FITS,
    RainChoice,
    check_cells,
    residual_years,
)
from groundshift.core.imagery.trend import ols_slope
from groundshift.core.observations.field_observations import VEGETATION_SEEN
from groundshift.core.opportunity.trend_rules import FLOOR_BETWEEN, ZoneJudge
from groundshift.models.describe_result import DescribeResult
from groundshift.models.field_observation import FieldObservation
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult
from groundshift.models.zone_trend import ZoneTrend

MIN_YEARS = 10
NO_TREND = "no trend"
_VERDICTS = {1: "greening", -1: "browning"}
_NEEDS_FLOOR = ("size", "both")


@dataclass(frozen=True)
class RecordCheck:
    """A record, what its cells showed, and each rule's verdict (empty, with the
    reason in skipped, when it was not judged). With rain taken out, explained
    counts the cells whose NDVI the rain explains, and falls those whose NDVI falls
    with rain. with_rain is the explained cells' median trend per year before the rain
    is taken out, to compare with the evidence's. All three are None otherwise."""

    observation: FieldObservation
    cells: int = 0
    years: int = 0
    evidence: ZoneTrend | None = None
    verdicts: dict[str, str] = field(default_factory=dict)
    skipped: str = ""
    explained: int | None = None
    falls: int | None = None
    with_rain: float | None = None


@dataclass(frozen=True)
class Tally:
    """One rule over the judged records. changes counts the records of greening or
    browning, and unchanged the records of no change. hits are the changes the rule
    saw, and wrong_way those it saw reversed. false_alarms are the unchanged
    records it called a change."""

    changes: int
    hits: int
    wrong_way: int
    unchanged: int
    false_alarms: int

    @property
    def missed(self) -> int:
        """Changes the rule called no trend."""
        return self.changes - self.hits - self.wrong_way


def check_record(
    yearly: xr.DataArray,
    observation: FieldObservation,
    rules: tuple[str, ...],
    alpha: float,
    rain: xr.DataArray | None = None,
    choice: RainChoice = RainChoice(),
) -> RecordCheck:
    """Judge one record by each rule on yearly, the Landsat download's yearly NDVI
    (correction, year, y, x), whose attrs["harmonize"] names the trend's own
    correction. size and both are left out without the corrections their floor
    reads. Given rain, monthly (time, y, x) on the same cells, the rules judge
    RESTREND's residuals under choice, with the trend test's alpha."""
    if observation.seen not in VEGETATION_SEEN:
        return RecordCheck(observation, skipped="a crop record: for the zones, not the rules")
    first, last = observation.years
    window = yearly.sel(year=(yearly.year >= first) & (yearly.year <= last))
    years = int(window.year.size)
    if years < MIN_YEARS:
        return RecordCheck(
            observation,
            years=years,
            skipped=f"{years} Landsat years in {first}-{last}; the rules need {MIN_YEARS}",
        )
    own = window.sel(correction=yearly.attrs.get("harmonize"), drop=True)
    box = observation.area
    inside = (
        (own.x >= box.min_lon)
        & (own.x <= box.max_lon)
        & (own.y >= box.min_lat)
        & (own.y <= box.max_lat)
    )
    mask = (inside & own.notnull().any("year")).transpose("y", "x")
    cells = int(mask.sum())
    if cells == 0:
        return RecordCheck(
            observation,
            years=years,
            skipped=f"no Landsat cell seen in {first}-{last} has its centre in the box",
        )
    explained = falls = with_rain = None
    if rain is not None:
        # Only the box's cells are fitted: the rest of the region is not read.
        check_cells(window, rain)
        rows, cols = (np.flatnonzero(mask.any(d).values) for d in ("x", "y"))
        fitted, status = residual_years(
            window.isel(y=rows, x=cols), rain.isel(y=rows, x=cols), choice, alpha
        )
        window = fitted.reindex(y=window.y, x=window.x)
        status = status.reindex(y=window.y, x=window.x)
        status = status.sel(correction=yearly.attrs.get("harmonize"), drop=True)
        status = status.transpose("y", "x").where(mask)
        explained, falls = int((status == FITS).sum()), int((status == FALLS).sum())
        if explained == 0:
            return RecordCheck(
                observation,
                cells,
                years,
                skipped=f"rain explains the NDVI of none of its {cells} cells "
                f"({falls} fall with rain)",
                explained=explained,
                falls=falls,
            )
        before = ols_slope(own.where(status == FITS).rename(year="time"))
        with_rain = float(before.median())
        # The residuals are missing outside the cells the rain explains, so those
        # cells drop out of the trend, the floor and the test by themselves.
        own = window.sel(correction=yearly.attrs.get("harmonize"), drop=True)

    score = xr.ones_like(own.isel(year=0, drop=True)).transpose("y", "x")
    score.attrs = {}
    describe = DescribeResult(
        suitability=SuitabilityResult(score=score, confidence=score),
        trend=TrendResult(slope=ols_slope(own.rename(year="time")), yearly=window),
    )
    has_floor = set(FLOOR_BETWEEN) <= set(window.correction.values.tolist())
    usable = [r for r in rules if has_floor or r not in _NEEDS_FLOOR]
    # One judge computes the evidence; each rule only reads it its own way.
    evidence = ZoneJudge(describe, "both" if has_floor else "significance", alpha).evidence(mask)
    verdicts = {}
    for rule in usable:
        judge = ZoneJudge(describe, rule, alpha)
        agreed = [v for d, v in _VERDICTS.items() if judge.agrees(evidence, d)]
        verdicts[rule] = agreed[0] if agreed else NO_TREND
    return RecordCheck(
        observation, cells, years, evidence, verdicts, "", explained, falls, with_rain
    )


def tally(checks: list[RecordCheck], rule: str) -> Tally:
    """How one rule fared over the records it judged."""
    judged = [c for c in checks if rule in c.verdicts]
    changes = [c for c in judged if c.observation.seen in _VERDICTS.values()]
    unchanged = [c for c in judged if c.observation.seen == "vegetation_unchanged"]
    return Tally(
        changes=len(changes),
        hits=sum(c.verdicts[rule] == c.observation.seen for c in changes),
        wrong_way=sum(c.verdicts[rule] not in (c.observation.seen, NO_TREND) for c in changes),
        unchanged=len(unchanged),
        false_alarms=sum(c.verdicts[rule] != NO_TREND for c in unchanged),
    )
