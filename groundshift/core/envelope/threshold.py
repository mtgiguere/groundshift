"""One climate variable's limits, scored as a trapezoid from 0 to 1.

A profile's thresholds (crop_profiles/*.yaml, climate_envelope.thresholds) are
each one of these; scorer.py takes their minimum.
"""

import math
from dataclasses import dataclass

import xarray as xr


@dataclass
class ClimateThreshold:
    """Viable and optimal limits for one variable, in the variable's unit.

    Outside the viable range the score is 0, inside the optimal range 1, and in
    between it rises or falls linearly. A side is left open by setting both its
    limits to -inf (or inf), as water.py does for a rainfall total's lower side.
    Raises ValueError unless viable_min <= optimal_min <= optimal_max <= viable_max.
    """

    viable_min: float
    optimal_min: float
    optimal_max: float
    viable_max: float

    def score(self, value: float | xr.DataArray) -> float | xr.DataArray:
        """The value's score, 0 to 1, cell by cell for a grid; NaN stays NaN."""
        if isinstance(value, xr.DataArray):
            return xr.apply_ufunc(self._score_scalar, value, vectorize=True)
        return self._score_scalar(value)

    def _score_scalar(self, value: float) -> float:
        # No data (sea, outside the data) has no score. Said first, rather than
        # left to fall through the comparisons, which makes numpy warn.
        if math.isnan(value):
            return math.nan
        if value < self.viable_min or value > self.viable_max:
            return 0.0
        if self.optimal_min <= value <= self.optimal_max:
            return 1.0
        if value < self.optimal_min:
            return (value - self.viable_min) / (self.optimal_min - self.viable_min)
        return (self.viable_max - value) / (self.viable_max - self.optimal_max)

    def __post_init__(self) -> None:
        # Half open, the ramp from an infinite limit to a finite one scores inf/inf.
        if math.isinf(self.viable_min) != math.isinf(self.optimal_min) or math.isinf(
            self.viable_max
        ) != math.isinf(self.optimal_max):
            raise ValueError(
                "A side is left open only with both its limits infinite: viable_min and "
                "optimal_min at -inf, or optimal_max and viable_max at inf."
            )
        if self.viable_min > self.optimal_min:
            raise ValueError(
                f"viable_min ({self.viable_min}) must not exceed optimal_min ({self.optimal_min})"
            )
        if self.optimal_min > self.optimal_max:
            raise ValueError(
                f"optimal_min ({self.optimal_min}) must not exceed optimal_max ({self.optimal_max})"
            )
        if self.optimal_max > self.viable_max:
            raise ValueError(
                f"optimal_max ({self.optimal_max}) must not exceed viable_max ({self.viable_max})"
            )
