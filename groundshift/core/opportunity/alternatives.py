"""Alternative crops ranked by how well each is projected to suit the land a crop is losing.

Prescribe finds a loss zone for each scenario and period (loss_zone_detector.py):
by default, cells where the crop scores 0.3 or more now and is projected to fall
by more than 0.1. Each other crop is scored on the same projected climates. For every
zone, its column is the crop's mean score over the zone's cells. A cell the crop
has no score for is left out of that mean, and the column is flagged as partial.
A crop is ranked by the average of its columns; a projection with no loss zone
has no column value and is left out. Ties keep the candidates' order.

Scores from different methods (a crop's cited climate limits, GAEZ v4 crop
cycles, GAEZ v4 perennials) all run 0 to 1 but are not the same scale: a 0.6
from one is not the same suitability as a 0.6 from another. So each crop is
named with its method, and a ranking across methods is a first guide, not a
measurement. The crop itself is given on the same zones for reference.

The limits-overlap ranking (transition_recommender.py) is what the API's
/transitions endpoint serves, which has no region to score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.grid import require_same_grid
from groundshift.models.loss_zone import LossZoneResult
from groundshift.models.predict_result import PredictResult


def scoring_method(profile: dict) -> str:
    """How a profile is scored, in a few words: its seasons' method, or its climate
    limits (the `thresholds` block, each limit cited in threshold_sources) when it
    has no season."""
    envelope = profile["climate_envelope"]
    gaez = [*(envelope.get("gaez_seasons") or [])]
    if envelope.get("winter_season"):
        gaez.append(envelope["winter_season"])
    methods = []
    if envelope.get("growing_season"):
        methods.append("Ecocrop growing season")
    if any(block.get("method") != "gaez_perennial" for block in gaez):
        methods.append("GAEZ v4 crop cycles")
    if any(block.get("method") == "gaez_perennial" for block in gaez):
        methods.append("GAEZ v4 perennial")
    return " + ".join(methods) or "climate limits"


@dataclass(frozen=True)
class Candidate:
    """A crop to compare, scored under each scenario and period that has a loss zone.
    Only its scores in the zone's cells are read, so it may be scored on those alone
    (core/envelope/cells_only.py)."""

    crop_id: str
    crop_name: str
    method: str
    projections: PredictResult


@dataclass(frozen=True)
class ZoneMeans:
    """A crop's mean projected score in each loss zone, in the zones' order.

    A mean is None where the projection has no loss zone, and NaN where the
    crop has no score in any of the zone's cells. partial is True where the
    crop has no score for some of the zone's cells, which the mean leaves out.
    score is the average of the means that are numbers, NaN when none is.
    """

    crop_id: str
    crop_name: str
    method: str
    means: tuple[float | None, ...]
    partial: tuple[bool, ...]

    @property
    def score(self) -> float:
        values = [m for m in self.means if m is not None and not math.isnan(m)]
        return sum(values) / len(values) if values else math.nan


@dataclass(frozen=True)
class AlternativesResult:
    """One column per loss zone: its scenario and horizon year, and its cell count.
    ranked holds the candidates, best first; current, the crop itself on the same
    zones, when it was given."""

    columns: tuple[tuple[str, int], ...]
    zone_cells: tuple[int, ...]
    ranked: list[ZoneMeans]
    current: ZoneMeans | None


def _zone_mean(score: xr.DataArray, mask: xr.DataArray) -> tuple[float | None, bool]:
    # The mean over the zone's cells that have a score, and whether any had none.
    in_zone = score.values[mask.values.astype(bool)]
    if in_zone.size == 0:
        return None, False
    scored = in_zone[~np.isnan(in_zone)]
    mean = float(scored.mean()) if scored.size else math.nan
    return mean, scored.size < in_zone.size


def _means(loss: LossZoneResult, crop: Candidate) -> ZoneMeans:
    by_key = {(p.scenario, p.horizon_year): p for p in crop.projections.projections}
    means, partial = [], []
    for zone in loss.zones:
        if not zone.mask.values.any():
            # No zone to rank in, so no score is needed.
            means.append(None)
            partial.append(False)
            continue
        projection = by_key.get((zone.scenario, zone.horizon_year))
        if projection is None:
            raise ValueError(
                f"{crop.crop_id} has no projection for {zone.scenario} / {zone.horizon_year}"
            )
        score = projection.suitability.score
        require_same_grid(zone.mask, score, what=f"The loss zone and {crop.crop_id}'s score")
        mean, part = _zone_mean(score, zone.mask)
        means.append(mean)
        partial.append(part)
    return ZoneMeans(crop.crop_id, crop.crop_name, crop.method, tuple(means), tuple(partial))


def rank_alternatives(
    loss: LossZoneResult,
    candidates: list[Candidate],
    current: Candidate | None = None,
) -> AlternativesResult:
    """The candidates ranked by their mean projected score in the loss zones, best
    first (the module docstring gives the rule); with current, the crop itself on the
    same zones. Raises ValueError for a candidate missing the projection of a zone
    with cells, or scored on another grid."""
    rows = [_means(loss, c) for c in candidates]
    # A crop with no score in any zone ranks last; the sort is stable, so ties keep
    # the candidates' order.
    rows.sort(key=lambda r: math.inf if math.isnan(r.score) else -r.score)
    return AlternativesResult(
        columns=tuple((z.scenario, z.horizon_year) for z in loss.zones),
        zone_cells=tuple(int(z.mask.values.sum()) for z in loss.zones),
        ranked=rows,
        current=None if current is None else _means(loss, current),
    )
