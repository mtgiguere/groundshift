"""A plugin's effect on the score (GroundshiftPlugin.score)."""

from dataclasses import dataclass

import xarray as xr

from groundshift.models.bounding_box import BoundingBox


def _validate_unit_array(array: xr.DataArray, name: str) -> None:
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        raise ValueError(f"{name} values must be in [0.0, 1.0]")


@dataclass
class SuitabilityModifier:
    """One plugin's modifier: three grids, each 0-1, on the score's grid (the
    aggregator refuses any other).

    factor_value: what the score is multiplied by if the stressor occurs (0
    eliminates viability, 1 has no effect); probability: how likely it occurs;
    confidence: how sure the plugin is of both. metadata carries "threat_tier"
    and, for the custom tier, "custom_weight" (core/aggregator.py). Raises
    ValueError for any value outside 0-1.
    """

    plugin_id: str
    region: BoundingBox
    factor_value: xr.DataArray
    probability: xr.DataArray
    confidence: xr.DataArray
    metadata: dict

    def __post_init__(self) -> None:
        _validate_unit_array(self.factor_value, "factor_value")
        _validate_unit_array(self.probability, "probability")
        _validate_unit_array(self.confidence, "confidence")
