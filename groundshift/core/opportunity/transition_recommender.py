"""Alternative crops ranked by how far their climate limits overlap the current crop's.

For each variable both profiles bound on both sides in their `thresholds`
block, the overlap is the Jaccard index of the viable ranges (viable_min to
viable_max): the length of their intersection over the length of their union.
A candidate's score is the mean over those variables, 0 to 1; with none shared
it is 0.

Only the `thresholds` block is compared, not seasons (growing_season,
winter_season, gaez_seasons), water balances or agro-climatic constraints.
Maize, wheat and cacao are scored on GAEZ seasons and keep only annual rainfall
(and, for wheat, the frost index) as thresholds. Prescribe compares profiles as
adjusted for the run's water regime (core/envelope/water.py): in a rain-fed run
judged by the water balance (the default) or an irrigated run their rainfall
totals are dropped, so they share no variable with another crop and every
overlap with them is 0. With --rainfall annual, and in the API, which compares
the profiles as written, they are compared on annual rainfall (and wheat's
frost index) alone.
"""

from __future__ import annotations

import math

from groundshift.models.transition_result import TransitionResult, TransitionSuggestion


def _jaccard_overlap(min1: float, max1: float, min2: float, max2: float) -> float:
    """Intersection over union of two ranges; 0 when the union has no length."""
    intersection = max(0.0, min(max1, max2) - max(min1, min2))
    union = max(max1, max2) - min(min1, min2)
    return intersection / union if union > 0 else 0.0


def _is_bounded(threshold: dict) -> bool:
    return math.isfinite(threshold["viable_min"]) and math.isfinite(threshold["viable_max"])


def _envelope_overlap(current: dict, candidate: dict) -> float:
    current_thresholds = current["climate_envelope"]["thresholds"]
    candidate_thresholds = candidate["climate_envelope"]["thresholds"]
    # A range open on one side (e.g. a heat limit with no lower bound) has no
    # width to compare, so only variables bounded in both profiles count.
    shared = {
        var
        for var in set(current_thresholds) & set(candidate_thresholds)
        if _is_bounded(current_thresholds[var]) and _is_bounded(candidate_thresholds[var])
    }
    if not shared:
        return 0.0
    scores = [
        _jaccard_overlap(
            current_thresholds[var]["viable_min"],
            current_thresholds[var]["viable_max"],
            candidate_thresholds[var]["viable_min"],
            candidate_thresholds[var]["viable_max"],
        )
        for var in shared
    ]
    return sum(scores) / len(scores)


class TransitionRecommender:
    """Ranks candidate crop profiles (as dicts) by overlap with a crop's thresholds."""

    def __init__(self, candidates: list[dict]):
        self._candidates = candidates

    def recommend(self, current_profile: dict) -> TransitionResult:
        """Every candidate but the crop itself, highest overlap first; ties keep the
        candidates' order."""
        current_id = current_profile["crop_id"]
        suggestions = [
            TransitionSuggestion(
                crop_id=c["crop_id"],
                crop_name=c["name"],
                overlap_score=_envelope_overlap(current_profile, c),
            )
            for c in self._candidates
            if c["crop_id"] != current_id
        ]
        suggestions.sort(key=lambda s: s.overlap_score, reverse=True)
        return TransitionResult(suggestions=suggestions)
