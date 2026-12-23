"""Loss zones: cells where a crop scores well now and is projected to fall.

A cell is in the zone when its baseline score is at least current_threshold
(default 0.3) and its projected change is below -delta_threshold (default 0.1).
Confidence is counted as for opportunity zones (gain_zone_detector.py) with the
signs reversed: the Landsat trend's median slope must be negative and the
Sentinel-2 divergence's median positive (the climate scores higher than the
vegetation seen). Every zone of a run has the same confidence.
"""

from __future__ import annotations

from groundshift.models.describe_result import DescribeResult
from groundshift.models.loss_zone import LossZone, LossZoneResult
from groundshift.models.prescribe_result import PrescribeResult


def _loss_confidence(describe_result: DescribeResult) -> str:
    signals = 1  # CMIP6 always present
    if describe_result.trend is not None:
        if float(describe_result.trend.slope.median()) < 0:
            signals += 1
    if describe_result.divergence is not None:
        if float(describe_result.divergence.surface.median()) > 0:
            signals += 1
    return {1: "low", 2: "medium", 3: "high"}[signals]


class LossZoneDetector:
    """Finds loss zones in each projection's change from the baseline."""

    def __init__(self, current_threshold: float = 0.3, delta_threshold: float = 0.1):
        self._current_threshold = current_threshold
        self._delta_threshold = delta_threshold

    @property
    def definition(self) -> str:
        """The rule in words, for a zone layer read outside Groundshift."""
        return (
            f"suitability now {self._current_threshold:g} or more "
            f"and falling by more than {self._delta_threshold:g}"
        )

    def detect(
        self, describe_result: DescribeResult, prescribe_result: PrescribeResult
    ) -> LossZoneResult:
        """One zone per scenario and horizon: a mask on the score grid, False where a
        cell has no score."""
        current = describe_result.suitability.score
        confidence = _loss_confidence(describe_result)
        zones = [
            LossZone(
                scenario=proj.scenario,
                horizon_year=proj.horizon_year,
                mask=(current >= self._current_threshold) & (proj.delta < -self._delta_threshold),
                confidence=confidence,
            )
            for proj in prescribe_result.change_projections
        ]
        return LossZoneResult(zones=zones)
