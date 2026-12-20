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
    def __init__(self, current_threshold: float = 0.3, delta_threshold: float = 0.1):
        self._current_threshold = current_threshold
        self._delta_threshold = delta_threshold

    @property
    def definition(self) -> str:
        # The rule in words, for a zone layer read outside Groundshift.
        return (
            f"suitability now {self._current_threshold:g} or more "
            f"and falling by more than {self._delta_threshold:g}"
        )

    def detect(
        self, describe_result: DescribeResult, prescribe_result: PrescribeResult
    ) -> LossZoneResult:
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
