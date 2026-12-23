"""Plugins applied to the climate envelope's score, in the phases that make scores.

The envelope (core/envelope) is computed first and is not a plugin. Scorer runs
each registered plugin that names the phase and accepts the crop: it fetches the
plugin's layer for the run's own region and period, puts it on the score's grid
(core/grid.py) and combines the modifiers (core/aggregator.py).
"""

from dataclasses import replace

import xarray as xr

from groundshift.core.aggregator import aggregate_modifiers
from groundshift.core.grid import on_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.time_range import TimeRange
from groundshift.plugins.registry import PluginRegistry

# Prescribe compares these scores and adds context (core/context) beside its
# recommendations; it produces no scores of its own.
_SCORING_PHASES = ("describe", "predict")


class Scorer:
    """Runs a registry's plugins on an envelope score, for describe or predict."""

    def __init__(self, registry: PluginRegistry) -> None:
        self._registry = registry

    def run(
        self,
        envelope: xr.DataArray,
        region: BoundingBox,
        time_range: TimeRange,
        crop_profile: dict,
        *,
        phase: str,
    ) -> SuitabilityResult:
        """Apply the plugins of this phase to the envelope score.

        time_range is the run's own: a projection's carries its scenario and
        horizon, and a plugin uses those or refuses (docs/PLUGIN.md). The
        result names each plugin that ran and the data it used. Raises
        ValueError for any phase but describe or predict.
        """
        if phase not in _SCORING_PHASES:
            raise ValueError(f"Only the describe or predict phase produces scores, not '{phase}'.")
        modifiers = []
        named = []
        for plugin in self._registry.list_plugins():
            meta = plugin.metadata
            if phase not in meta.phase_applicability or not plugin.validate_config(crop_profile):
                continue
            layer = plugin.fetch_data(region, time_range)
            # Plugin layers come on their own grids (1°, 0.1°); scored on the
            # score's cells, so every cell is combined with its own value.
            layer = replace(layer, data=on_grid(layer.data, envelope))
            modifiers.append(plugin.score(layer, crop_profile))
            named.append(f"{meta.name}: {layer.provenance}")
        return replace(aggregate_modifiers(envelope, modifiers), plugins=tuple(named))
