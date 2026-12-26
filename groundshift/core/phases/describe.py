"""Describe: how well the current climate suits a crop, and the checks beside it.

Scores the climate envelope (core/envelope) over the baseline period and
applies describe-phase plugins. Each optional source adds its part: the
Sentinel-2 divergence, the Landsat NDVI trend, and the comparison with GAEZ v5's
suitability index and with its climate-only layer (fc0). None of them changes
the score.
"""

from __future__ import annotations

from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.imagery.divergence import compute_divergence
from groundshift.core.imagery.imagery_source import ImagerySource
from groundshift.core.reference.gaez_comparison import compare_with_gaez
from groundshift.core.reference.gaez_source import GaezSource
from groundshift.core.scorer import Scorer
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.describe_result import DescribeResult
from groundshift.models.gaez_comparison_result import GaezComparisonResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.time_range import TimeRange
from groundshift.models.trend_result import TrendResult
from groundshift.plugins.registry import PluginRegistry


class DescribePhaseRunner:
    """Runs describe; a source left as None leaves its part of the result None."""

    def __init__(
        self,
        climate_source: ClimateDataSource,
        registry: PluginRegistry,
        imagery_source: ImagerySource | None = None,
        landsat_source: ImagerySource | None = None,
        gaez_source: GaezSource | None = None,
        gaez_climate_source: GaezSource | None = None,
    ) -> None:
        self._source = climate_source
        self._scorer = Scorer(registry)
        self._imagery_source = imagery_source
        self._landsat_source = landsat_source
        self._gaez_source = gaez_source
        self._gaez_climate_source = gaez_climate_source

    def run(self, profile: dict, region: BoundingBox, time_range: TimeRange) -> DescribeResult:
        """The profile scored on the climate source over time_range, with each check.

        A GAEZ comparison is None, too, when the profile names no GAEZ code for that
        layer (gaez_crop_code, gaez_climate_code). A missing file raises the
        source's error (FileNotFoundError, or GaezDataNotFoundError).
        """
        envelope = compute_envelope(profile, self._source, region, time_range)
        suitability = self._scorer.run(envelope, region, time_range, profile, phase="describe")
        divergence = None
        if self._imagery_source is not None:
            ndvi = self._imagery_source.fetch("ndvi", region, time_range)
            divergence = compute_divergence(suitability, ndvi)
        trend = None
        if self._landsat_source is not None:
            slope = self._landsat_source.fetch("ndvi_trend", region, time_range)
            try:
                yearly = self._landsat_source.fetch("ndvi_years", region, time_range)
            except (FileNotFoundError, KeyError):
                # Without the yearly file only the sign rule can judge a zone's
                # trend (core/opportunity/trend_rules.py); the others ask for it.
                yearly = None
            trend = TrendResult(slope=slope, yearly=yearly)
        return DescribeResult(
            suitability=suitability,
            divergence=divergence,
            trend=trend,
            gaez_comparison=_compare(
                suitability, region, self._gaez_source, profile.get("gaez_crop_code")
            ),
            gaez_climate_comparison=_compare(
                suitability, region, self._gaez_climate_source, profile.get("gaez_climate_code")
            ),
        )


def _compare(
    suitability: SuitabilityResult,
    region: BoundingBox,
    source: GaezSource | None,
    crop_code: str | None,
) -> GaezComparisonResult | None:
    # Crops GAEZ v5 does not model (e.g. wine grape) have no code.
    if source is None or crop_code is None:
        return None
    return compare_with_gaez(suitability, source.fetch(crop_code, region))
