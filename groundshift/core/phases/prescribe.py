"""Prescribe: the change in suitability from the baseline to each projection.

The change is the projected score minus the baseline score, per cell, -1 to +1
(NaN where either is missing). The opportunity and loss zones (core/opportunity),
the alternative crops and the context (core/context) are built on it by the
caller (cli.run_prescribe).
"""

from __future__ import annotations

from groundshift.core.grid import require_same_grid
from groundshift.models.describe_result import DescribeResult
from groundshift.models.predict_result import PredictResult
from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult


class PrescribePhaseRunner:
    """Turns describe's and predict's scores into change surfaces."""

    def run(
        self, describe_result: DescribeResult, predict_result: PredictResult
    ) -> PrescribeResult:
        """One change per projection. Raises ValueError if a projection is on another grid
        than the baseline."""
        current = describe_result.suitability.score
        for proj in predict_result.projections:
            require_same_grid(
                current,
                proj.suitability.score,
                what=f"The baseline and the {proj.scenario} {proj.horizon_year} projection",
            )
        change_projections = [
            ChangeProjection(
                scenario=proj.scenario,
                horizon_year=proj.horizon_year,
                delta=proj.suitability.score - current,
            )
            for proj in predict_result.projections
        ]
        return PrescribeResult(change_projections=change_projections)
