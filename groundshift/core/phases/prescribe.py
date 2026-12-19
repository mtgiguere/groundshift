from __future__ import annotations

from groundshift.core.grid import require_same_grid
from groundshift.models.describe_result import DescribeResult
from groundshift.models.predict_result import PredictResult
from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult


class PrescribePhaseRunner:
    def run(
        self, describe_result: DescribeResult, predict_result: PredictResult
    ) -> PrescribeResult:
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
