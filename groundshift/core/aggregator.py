"""Plugin modifiers combined with the climate envelope's score, by threat tier.

Each modifier's effective factor is 1 - probability x (1 - factor_value).
Existential modifiers cap the score (the lowest wins: Liebig's law of the
minimum), stress modifiers multiply it, and custom modifiers multiply it raised
to their custom_weight; the result is clipped to 0-1 (docs/ARCHITECTURE.md,
"Full Aggregation Formula"). No plugin ships today, so the envelope's score
passes through unchanged.
"""

import xarray as xr

from groundshift.core.grid import require_same_grid
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.suitability_result import SuitabilityResult


def aggregate_modifiers(
    envelope: xr.DataArray,
    modifiers: list[SuitabilityModifier],
) -> SuitabilityResult:
    """The envelope's score with every modifier applied, and the modifiers' mean confidence.

    Both are 0-1 on the envelope's grid; with no modifiers the confidence is 1
    everywhere. A modifier's tier and weight are read from its metadata dict
    ("threat_tier": any tier but existential or custom, or none, is stress;
    "custom_weight", default 1).
    Raises ValueError if a modifier is on another grid.
    """
    if not modifiers:
        return SuitabilityResult(score=envelope, confidence=xr.ones_like(envelope))

    ceiling = envelope.copy()
    stress_factor = xr.ones_like(envelope)
    custom_factor = xr.ones_like(envelope)
    confidence_sum = xr.zeros_like(envelope)

    for m in modifiers:
        require_same_grid(
            envelope,
            m.factor_value,
            m.probability,
            m.confidence,
            what=f"Plugin '{m.plugin_id}' and the suitability score",
        )
        tier = m.metadata.get("threat_tier", "stress")
        weight = float(m.metadata.get("custom_weight", 1.0))
        effective = 1.0 - m.probability * (1.0 - m.factor_value)

        if tier == "existential":
            ceiling = xr.where(effective < ceiling, effective, ceiling)
        elif tier == "custom":
            custom_factor = custom_factor * (effective**weight)
        else:
            stress_factor = stress_factor * effective

        confidence_sum = confidence_sum + m.confidence

    score = (ceiling * stress_factor * custom_factor).clip(0.0, 1.0)
    aggregate_confidence = (confidence_sum / len(modifiers)).clip(0.0, 1.0)

    return SuitabilityResult(score=score, confidence=aggregate_confidence)
