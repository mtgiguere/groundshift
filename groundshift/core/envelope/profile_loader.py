"""Build the threshold scorer from a loaded profile's climate_envelope.thresholds.

The profile is read and checked by yaml_loader.py; this only turns its threshold
block into ClimateThresholds. Seasons are scored separately (climate_envelope.py).
"""

from groundshift.core.envelope.scorer import EnvelopeScorer
from groundshift.core.envelope.threshold import ClimateThreshold


def envelope_scorer_from_profile(profile: dict) -> EnvelopeScorer:
    """An EnvelopeScorer over the profile's thresholds, each needing all four bounds
    (a missing one raises KeyError)."""
    thresholds = {
        name: ClimateThreshold(
            viable_min=t["viable_min"],
            optimal_min=t["optimal_min"],
            optimal_max=t["optimal_max"],
            viable_max=t["viable_max"],
        )
        for name, t in (profile["climate_envelope"].get("thresholds") or {}).items()
    }
    return EnvelopeScorer(thresholds)
