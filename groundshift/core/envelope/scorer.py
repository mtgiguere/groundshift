"""Score a profile's thresholds together: the most limiting variable sets the score.

Each variable is scored by its own trapezoid (threshold.py) and the scores
combined by their minimum, after Liebig's law of the minimum: plenty of one
condition cannot make up for too little of another.
"""

import functools

import numpy as np
import xarray as xr

from groundshift.core.envelope.threshold import ClimateThreshold
from groundshift.core.grid import require_same_grid


class EnvelopeScorer:
    """Named ClimateThresholds, scored together by their minimum."""

    def __init__(self, thresholds: dict[str, ClimateThreshold]) -> None:
        self._thresholds = thresholds

    def score(self, values: dict[str, float | xr.DataArray]) -> float | xr.DataArray:
        """The lowest of the variables' scores, 0 to 1; NaN in a cell where any is NaN.

        `values` holds each threshold's variable, by name, as numbers or grids;
        the grids must have identical coordinates (core/grid.py) or ValueError
        is raised.
        """
        require_same_grid(*values.values(), what="The climate variables of one profile")
        scores = [t.score(values[name]) for name, t in self._thresholds.items()]
        return functools.reduce(np.minimum, scores)
