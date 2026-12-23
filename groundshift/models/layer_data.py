"""What a plugin fetched (GroundshiftPlugin.fetch_data)."""

from dataclasses import dataclass

import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


@dataclass
class LayerData:
    """What a plugin fetched, and what data it is.

    provenance names the dataset, its period and, for a projection, its
    scenario: it is printed beside every result the layer changes, so a
    reader can see what a score rests on. Raises ValueError if it is blank.
    """

    plugin_id: str
    region: BoundingBox
    time_range: TimeRange
    data: xr.DataArray
    metadata: dict
    provenance: str

    def __post_init__(self) -> None:
        if not self.provenance.strip():
            raise ValueError(f"Plugin '{self.plugin_id}': a layer's provenance must name its data.")
