"""The result of the predict phase (core/phases/predict.py)."""

from dataclasses import dataclass

from groundshift.models.suitability_result import SuitabilityResult


@dataclass
class PredictProjection:
    """The suitability under one scenario (e.g. ssp245) and horizon year (e.g. 2040)."""

    scenario: str
    horizon_year: int
    suitability: SuitabilityResult


@dataclass
class PredictResult:
    """One projection per scenario and horizon, scenario by scenario."""

    projections: list[PredictProjection]
