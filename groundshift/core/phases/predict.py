"""Predict: how well a crop suits the projected climate, per scenario and horizon.

Each projection is scored with the same envelope as describe (core/envelope),
from the climate source's data for that scenario and horizon year, then with
predict-phase plugins.
"""

from __future__ import annotations

from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.scorer import Scorer
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.predict_result import PredictProjection, PredictResult
from groundshift.models.time_range import TimeRange
from groundshift.plugins.registry import PluginRegistry


class PredictPhaseRunner:
    """Scores a crop for every scenario and horizon year given, scenario by scenario."""

    def __init__(
        self,
        climate_source: ClimateDataSource,
        registry: PluginRegistry,
        scenarios: list[str],
        horizons: list[int],
    ) -> None:
        self._source = climate_source
        self._scorer = Scorer(registry)
        self._scenarios = scenarios
        self._horizons = horizons

    def run(self, profile: dict, region: BoundingBox, time_range: TimeRange) -> PredictResult:
        """One projection per scenario x horizon: each is scored on a TimeRange with
        time_range's start and end and its own scenario and horizon_year."""
        projections = []
        for scenario in self._scenarios:
            for horizon in self._horizons:
                tr = TimeRange(
                    start=time_range.start,
                    end=time_range.end,
                    scenario=scenario,
                    horizon_year=horizon,
                )
                envelope = compute_envelope(profile, self._source, region, tr)
                suitability = self._scorer.run(envelope, region, tr, profile, phase="predict")
                projections.append(
                    PredictProjection(
                        scenario=scenario, horizon_year=horizon, suitability=suitability
                    )
                )
        return PredictResult(projections=projections)
