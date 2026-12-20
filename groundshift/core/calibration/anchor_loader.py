from groundshift.models.bounding_box import BoundingBox
from groundshift.models.calibration_anchor import CalibrationAnchor


def load_anchors_from_profile(profile: dict) -> list[CalibrationAnchor]:
    """Return calibration anchors declared in a crop profile dict.

    Returns an empty list when the profile has no ``calibration_anchors`` key.
    """
    raw = profile.get("calibration_anchors", [])
    anchors = []
    for entry in raw:
        min_lon, min_lat, max_lon, max_lat = entry["bbox"]
        band = entry.get("elevation_m")
        anchors.append(
            CalibrationAnchor(
                anchor_id=entry["id"],
                name=entry["name"],
                role=entry["role"],
                region=BoundingBox(
                    min_lon=min_lon,
                    min_lat=min_lat,
                    max_lon=max_lon,
                    max_lat=max_lat,
                ),
                notes=entry.get("notes", ""),
                water=entry.get("water", "rainfed"),
                elevation_m=None if band is None else (float(band[0]), float(band[1])),
                elevation_source=entry.get("elevation_source", ""),
            )
        )
    return anchors
