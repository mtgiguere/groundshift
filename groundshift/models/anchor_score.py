from dataclasses import dataclass

from groundshift.models.calibration_anchor import CalibrationAnchor


@dataclass
class AnchorScore:
    anchor: CalibrationAnchor
    score: float
    confidence: float
    expected_min: float | None
    alert_triggered: bool
    # Why the anchor was not judged in this run (e.g. another water regime).
    not_checked: str = ""
