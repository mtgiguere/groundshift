"""Loss zones: cells where a crop scores well now and is projected to fall.

A cell is in the zone when its baseline score is at least current_threshold
(default 0.3) and its projected change is below -delta_threshold (default 0.1).
Both cuts are Groundshift's choices; no source sets them.
Confidence is counted as for opportunity zones, on the zone's own cells, with
the Landsat trend browning there by the trend rule (trend_rules.py;
zone_confidence.py).
"""

from __future__ import annotations

from groundshift.core.opportunity.trend_rules import (
    ALPHA,
    DEFAULT_TREND_RULE,
    TREND_RULES,
    ZoneJudge,
)
from groundshift.core.opportunity.zone_confidence import LOSING, tier
from groundshift.models.describe_result import DescribeResult
from groundshift.models.loss_zone import LossZone, LossZoneResult
from groundshift.models.prescribe_result import PrescribeResult


class LossZoneDetector:
    """Finds loss zones in each projection's change from the baseline."""

    def __init__(
        self,
        current_threshold: float = 0.3,
        delta_threshold: float = 0.1,
        trend_rule: str = DEFAULT_TREND_RULE,
        alpha: float = ALPHA,
    ):
        """trend_rule judges whether the zone's own Landsat trend agrees (sign, size,
        significance or both, at alpha; significance by default; trend_rules.py).
        Raises ValueError for another rule."""
        if trend_rule not in TREND_RULES:
            raise ValueError(
                f"the trend rule is sign, size, significance or both, not {trend_rule!r}"
            )
        self._current_threshold = current_threshold
        self._delta_threshold = delta_threshold
        self._trend_rule, self._alpha = trend_rule, alpha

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
        judge = ZoneJudge(describe_result, self._trend_rule, self._alpha)
        zones = []
        for proj in prescribe_result.change_projections:
            mask = (current >= self._current_threshold) & (proj.delta < -self._delta_threshold)
            evidence = judge.evidence(mask)
            zones.append(
                LossZone(
                    scenario=proj.scenario,
                    horizon_year=proj.horizon_year,
                    mask=mask,
                    confidence=tier(judge, evidence, LOSING),
                    trend=evidence if describe_result.trend is not None else None,
                )
            )
        return LossZoneResult(zones=zones)
