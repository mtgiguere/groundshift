"""The interface every plugin implements; docs/PLUGIN.md has the full contract and rules."""

from abc import ABC, abstractmethod

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.layer_data import LayerData
from groundshift.models.plugin_metadata import PluginMetadata
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.time_range import TimeRange


class GroundshiftPlugin(ABC):
    """Data that modifies the climate score in describe, predict or both.

    The scorer (core/scorer.py) runs a plugin when its metadata names the phase
    and validate_config accepts the crop: it calls fetch_data, puts the layer on
    the score's grid, and passes it to score.
    """

    @property
    @abstractmethod
    def metadata(self) -> PluginMetadata:
        """Who the plugin is, its data, its threat tier and the phases it runs in."""
        ...

    @abstractmethod
    def validate_config(self, crop_profile: dict) -> bool:
        """True if the plugin can run for this crop profile."""
        ...

    @abstractmethod
    def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
        """The evidence for the run's own period and scenario (time_range), or raise;
        never a default scenario or year. LayerData.provenance names the data."""
        ...

    @abstractmethod
    def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
        """The modifier, cell by cell on the layer's grid (by now the score's)."""
        ...

    @abstractmethod
    def describe(self, score: SuitabilityModifier) -> str:
        """A plain-language explanation of the modifier, for reports read by partners."""
        ...
