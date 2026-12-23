"""A calibration anchor's score in one run (core/calibration/anchor_scorer.py)."""

from dataclasses import dataclass

from groundshift.models.calibration_anchor import CalibrationAnchor


@dataclass
class AnchorScore:
    """An anchor's score and confidence, 0-1, and whether it alerted.

    Both are means over the anchor's cells, weighted by harvested area where the
    crop map can place the crop; NaN when no cell in the box has a score.
    expected_min is the role's floor: None for a stress reference, and for an
    anchor not judged in this run.
    """

    anchor: CalibrationAnchor
    score: float
    confidence: float
    expected_min: float | None
    alert_triggered: bool
    # Why the anchor was not judged in this run (e.g. another water regime).
    not_checked: str = ""
    # Which cells the score stands on: the crop's own (weighted by harvested
    # area) or the whole box, and why. Empty when no crop map was used.
    basis: str = ""
