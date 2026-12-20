from __future__ import annotations

from dataclasses import dataclass, field

from groundshift.models.divergence_result import DivergenceResult
from groundshift.models.gaez_comparison_result import GaezComparisonResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult


@dataclass
class DescribeResult:
    suitability: SuitabilityResult
    divergence: DivergenceResult | None = field(default=None)
    trend: TrendResult | None = field(default=None)
    # Against GAEZ v5's suitability index (soil and terrain included) and
    # against its climate-only constraint factor.
    gaez_comparison: GaezComparisonResult | None = field(default=None)
    gaez_climate_comparison: GaezComparisonResult | None = field(default=None)
