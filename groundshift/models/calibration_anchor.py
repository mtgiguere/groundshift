from dataclasses import dataclass, field

from groundshift.models.bounding_box import BoundingBox

_WATER_REGIMES = ("rainfed", "irrigated")
_VALID_ROLES = frozenset({"origin_center", "production_reference", "stress_reference"})


@dataclass
class CalibrationAnchor:
    anchor_id: str
    name: str
    role: str
    region: BoundingBox
    notes: str = field(default="")
    # "irrigated" anchors are checked only in irrigated runs, rain-fed ones
    # only in rain-fed runs (core/envelope/water.py).
    water: str = field(default="rainfed")

    def __post_init__(self) -> None:
        if self.water not in _WATER_REGIMES:
            raise ValueError(f"water must be one of {_WATER_REGIMES}, got '{self.water}'")
        if self.role not in _VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(_VALID_ROLES)}, got '{self.role}'")
