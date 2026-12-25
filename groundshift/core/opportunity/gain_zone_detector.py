"""Opportunity zones: cells where a crop scores low now and is projected to gain.

A cell is in the zone when its baseline score is below current_threshold
(default 0.3) and its projected change is above delta_threshold (default 0.1).
Confidence counts the signals that agree on the zone's own cells: the CMIP6
projection always, and the Landsat NDVI trend if it is greening there
(zone_confidence.py, which says why the Sentinel-2 divergence is not counted).
"""

from __future__ import annotations

from groundshift.core.opportunity.zone_confidence import GAINING, zone_confidence
from groundshift.models.describe_result import DescribeResult
from groundshift.models.opportunity_zone import OpportunityZone, OpportunityZoneResult
from groundshift.models.prescribe_result import PrescribeResult


class GainZoneDetector:
    """Finds opportunity zones in each projection's change from the baseline."""

    def __init__(self, current_threshold: float = 0.3, delta_threshold: float = 0.1):
        self._current_threshold = current_threshold
        self._delta_threshold = delta_threshold

    @property
    def definition(self) -> str:
        """The rule in words, for a zone layer read outside Groundshift."""
        return (
            f"suitability now below {self._current_threshold:g} "
            f"and rising by more than {self._delta_threshold:g}"
        )

    def detect(
        self, describe_result: DescribeResult, prescribe_result: PrescribeResult
    ) -> OpportunityZoneResult:
        """One zone per scenario and horizon: a mask on the score grid, False where a
        cell has no score."""
        current = describe_result.suitability.score
        zones = []
        for proj in prescribe_result.change_projections:
            mask = (current < self._current_threshold) & (proj.delta > self._delta_threshold)
            zones.append(
                OpportunityZone(
                    scenario=proj.scenario,
                    horizon_year=proj.horizon_year,
                    mask=mask,
                    confidence=zone_confidence(describe_result, mask, GAINING),
                )
            )
        return OpportunityZoneResult(zones=zones)
