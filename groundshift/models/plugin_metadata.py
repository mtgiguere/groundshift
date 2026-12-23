"""What a plugin declares about itself (GroundshiftPlugin.metadata)."""

from dataclasses import dataclass
from typing import Literal

_VALID_TIERS = {"existential", "stress", "custom"}
# Plugins change scores, so they run in the phases that make them. What
# prescribe shows beside its recommendations is context (core/context), cited
# and never multiplied into a score.
PHASES = ("describe", "predict")


@dataclass
class PluginMetadata:
    """A plugin's identity, its data, the phases it runs in and its threat tier.

    threat_tier says how the aggregator combines its modifier (core/aggregator.py):
    existential caps the score, stress multiplies it, custom multiplies it raised
    to custom_weight. The plugin copies both into its modifier's metadata, which
    is where the aggregator reads them. Raises ValueError for an unknown tier, or
    a phase_applicability that is empty or names anything but describe and predict.
    """

    plugin_id: str
    name: str
    version: str
    description: str
    author: str
    compatible_crops: list[str]
    data_sources: list[str]
    requires_network: bool
    phase_applicability: list[str]
    threat_tier: Literal["existential", "stress", "custom"] = "stress"
    custom_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.threat_tier not in _VALID_TIERS:
            raise ValueError(
                f"threat_tier must be one of {sorted(_VALID_TIERS)}, got '{self.threat_tier}'"
            )
        unknown = [p for p in self.phase_applicability if p not in PHASES]
        if not self.phase_applicability or unknown:
            hint = (
                " (prescribe context is not a plugin: see groundshift/core/context)"
                if "prescribe" in unknown
                else ""
            )
            raise ValueError(
                f"Plugin '{self.plugin_id}': phase_applicability must name one or more of "
                f"{', '.join(PHASES)}; got {self.phase_applicability}{hint}"
            )
