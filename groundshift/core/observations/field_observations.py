"""Field observations: what people on the ground saw, read from field_observations/
and checked (docs/USAGE.md, "Field observations").

A file is field_observations/<region>/<contributor-id>.yaml, one per contributing
organisation and region. It names its contributor, an organisation, and its
licence, then lists its records. A file whose licence does not let it be shared
goes under field_observations/local/<region>/ instead, which git ignores: it is
read, never committed, like the WorldClim data.

What the format refuses, so that no farm and no person can be found from a file:
- a place finer than a box MIN_BOX_DEGREES on a side (about 11 km). There are no
  points, and administrative units are not read yet;
- any field it does not have, so a name, a phone number or a farm's coordinates
  has nowhere to go.
It also refuses a record with no source or no years, as an uncited threshold is
refused.

These are Groundshift's own choices, and no source sets them: the 0.1° side, and
the lists of what was seen (SEEN), its causes (CAUSES) and how it is known
(HOW_KNOWN).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

import yaml

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.field_observation import FieldObservation
from groundshift.regions.resolver import UnknownRegionError, region_ids, resolve_region

# The least side of a record's box, in degrees: about 11 km, so no farm can be
# found from a file. A Groundshift choice.
MIN_BOX_DEGREES = 0.1

SEEN = (
    "crop_declining",  # yields falling, trees dying
    "crop_abandoned",
    "crop_expanding",
    "crop_switched",  # with to: the crop it went to
    "crop_unchanged",
    "greening",  # the vegetation, whatever the crop
    "browning",
    "vegetation_unchanged",
)
CROP_SEEN = tuple(s for s in SEEN if s.startswith("crop_"))
VEGETATION_SEEN = tuple(s for s in SEEN if s not in CROP_SEEN)

# Causes as reported. Only the climate ones could speak for or against a zone,
# which is a claim about climate; any cause counts when asking whether the
# satellite sees what people saw.
CLIMATE_CAUSES = ("drought", "heat", "erratic_rain", "frost")
CAUSES = (
    *CLIMATE_CAUSES,
    "pests_disease",
    "prices",
    "land_clearing",
    "irrigation",
    "conservation",  # exclosures, terracing, tree planting
    "grazing",
    "policy",
    "conflict",
    "labour",
    "other",
    "unknown",
)
HOW_KNOWN = ("field_visit", "farmer_survey", "extension_records", "published_study")

# Licences, by SPDX id, that let a file be committed and shared with the code.
SHAREABLE_LICENCES = ("CC0-1.0", "PDDL-1.0", "CC-BY-4.0", "ODC-By-1.0", "CC-BY-SA-4.0", "ODbL-1.0")

FILE_FIELDS = ("contributor", "licence", "observations")
REQUIRED_FIELDS = ("id", "area", "years", "seen", "how_known", "recorded", "source")
OBSERVATION_FIELDS = (*REQUIRED_FIELDS, "crop", "to", "cause", "place", "extent")
LOCAL = "local"
TEMPLATE = "TEMPLATE.yaml"  # beside the region folders, for contributors to copy


class ObservationError(ValueError):
    """A field observation the format refuses; the message names the file, the
    record and why."""


def shareable(licence: str) -> bool:
    """Whether a file under licence may be committed and shared with the code."""
    return licence in SHAREABLE_LICENCES


def load_observations(folder: Path) -> list[FieldObservation]:
    """Every record under folder, the committed files' then local/'s, each checked.

    Returns an empty list when folder does not exist. Raises ObservationError for
    the first file or record the format refuses, and for a file outside a region's
    folder, which would otherwise go unread without anyone knowing.
    """
    found: list[FieldObservation] = []
    for base, local in ((folder, False), (folder / LOCAL, True)):
        if not base.is_dir():
            continue
        misplaced = sorted(p for p in base.glob("*.yaml") if local or p.name != TEMPLATE)
        if misplaced:
            raise ObservationError(
                f"{misplaced[0]}: a file goes in a region's folder, {base}/<region>/ "
                f"({', '.join(region_ids())})"
            )
        regions = sorted(p for p in base.iterdir() if p.is_dir() and (local or p.name != LOCAL))
        for region_dir in regions:
            for path in sorted(region_dir.glob("*.yaml")):
                found.extend(_read_file(path, region_dir.name, local))
    return found


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _listed(value: object, allowed: tuple[str, ...]) -> str:
    return f"{value} is not on the list ({', '.join(allowed)})"


def _read_file(path: Path, region: str, local: bool) -> list[FieldObservation]:
    def refuse(why: str) -> ObservationError:
        return ObservationError(f"{path}: {why}")

    try:
        region_box = resolve_region(region)
    except UnknownRegionError:
        raise refuse(f"its folder, {region}, names no region ({', '.join(region_ids())})")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise refuse(f"a file holds {', '.join(FILE_FIELDS)}")
    extra = sorted(set(content) - set(FILE_FIELDS))
    if extra:
        raise refuse(f"{', '.join(extra)}: not a field of a file ({', '.join(FILE_FIELDS)})")
    contributor = _text(content.get("contributor"))
    if not contributor:
        raise refuse("contributor: the organisation the records are from, never a person")
    licence = _text(content.get("licence"))
    if not licence:
        raise refuse("licence: the terms the records may be used under, such as CC-BY-4.0")
    if not local and not shareable(licence):
        raise refuse(
            f"its licence, {licence}, does not let it be shared ({', '.join(SHAREABLE_LICENCES)} "
            f"do): move it to field_observations/local/{region}/, which is never committed"
        )
    entries = content.get("observations")
    if not isinstance(entries, list) or not entries:
        raise refuse("observations: a list of at least one record")

    records: list[FieldObservation] = []
    for entry in entries:
        label = entry.get("id") if isinstance(entry, dict) else None

        def refuse_record(why: str, label: object = label) -> ObservationError:
            return refuse(f"record {label}: {why}")

        record = _read_record(entry, refuse_record, region, region_box)
        if any(r.id == record["id"] for r in records):
            raise refuse_record(f"id: {record['id']} is used twice in the file")
        records.append(
            FieldObservation(
                region=region,
                contributor=contributor,
                licence=licence,
                file=path,
                local=local,
                **record,
            )  # fmt: skip
        )
    return records


def _read_record(
    entry: object,
    refuse: Callable[[str], ObservationError],
    region: str,
    region_box: BoundingBox,
) -> dict:
    if not isinstance(entry, dict):
        raise refuse(f"a record is a set of fields ({', '.join(OBSERVATION_FIELDS)})")
    extra = sorted(set(entry) - set(OBSERVATION_FIELDS))
    if extra:
        raise refuse(
            f"{', '.join(extra)}: not a field of the format ({', '.join(OBSERVATION_FIELDS)}). "
            "A person's name, a contact or a farm's location has no place in it"
        )
    for field in REQUIRED_FIELDS:
        if entry.get(field) is None or entry.get(field) == "":
            raise refuse(f"{field}: missing; every record has {', '.join(REQUIRED_FIELDS)}")

    record_id = _text(entry["id"])
    if not record_id:
        raise refuse("id: a name for the record, unique in its file")
    source = _text(entry["source"])
    if not source:
        raise refuse("source: where the record comes from, a report or a citation")
    area = _read_area(entry["area"], refuse, region, region_box)
    recorded = _read_date(entry["recorded"], refuse)
    years = _read_years(entry["years"], refuse, recorded)

    seen = entry["seen"]
    if seen not in SEEN:
        raise refuse(f"seen: {_listed(seen, SEEN)}")
    crop = _text(entry.get("crop")).lower() or None
    if seen in CROP_SEEN and crop is None:
        raise refuse(f"crop: a {seen} record names its crop")
    to = _text(entry.get("to")).lower() or None
    if seen == "crop_switched" and to is None:
        raise refuse("to: a crop_switched record names the crop it went to")
    if seen != "crop_switched" and to is not None:
        raise refuse(f"to: only a crop_switched record names a crop it went to, not a {seen} one")

    causes = entry.get("cause", ["unknown"])
    causes = [causes] if isinstance(causes, str) else causes
    if not isinstance(causes, list) or not causes:
        raise refuse(f"cause: a list from {', '.join(CAUSES)}")
    for cause in causes:
        if cause not in CAUSES:
            raise refuse(f"cause: {_listed(cause, CAUSES)}")
    how_known = entry["how_known"]
    if how_known not in HOW_KNOWN:
        raise refuse(f"how_known: {_listed(how_known, HOW_KNOWN)}")

    return {
        "id": record_id,
        "area": area,
        "years": years,
        "seen": seen,
        "how_known": how_known,
        "recorded": recorded,
        "source": source,
        "cause": tuple(causes),
        "crop": crop,
        "to": to,
        "place": _text(entry.get("place")),
        "extent": _text(entry.get("extent")),
    }


def _read_area(
    area: object, refuse: Callable[[str], ObservationError], region: str, region_box: BoundingBox
) -> BoundingBox:
    least = f"bbox: [west, south, east, north] in degrees, at least {MIN_BOX_DEGREES:g}° a side"
    if not isinstance(area, dict):
        raise refuse(f"area: give {least}")
    if "admin" in area:
        raise refuse(f"area: admin units are not read yet; give {least}, and name it in place:")
    other = sorted(set(area) - {"bbox"})
    if other:
        raise refuse(f"area: {', '.join(other)} is not read; give {least}")
    bbox = area.get("bbox")
    if not (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in bbox)
    ):
        raise refuse(f"area: give {least}")
    try:
        box = BoundingBox(*(float(v) for v in bbox))
    except ValueError as exc:
        raise refuse(f"area: {exc}")
    # A hair's tolerance, as 38.1 + 0.1 is not exactly 38.2 in floating point.
    if min(box.max_lon - box.min_lon, box.max_lat - box.min_lat) < MIN_BOX_DEGREES - 1e-9:
        raise refuse(f"area: {bbox} is too small to keep a farm from being found; give {least}")
    inside = (
        box.min_lon >= region_box.min_lon
        and box.max_lon <= region_box.max_lon
        and box.min_lat >= region_box.min_lat
        and box.max_lat <= region_box.max_lat
    )
    if not inside:
        bounds = [region_box.min_lon, region_box.min_lat, region_box.max_lon, region_box.max_lat]
        raise refuse(f"area: {bbox} lies outside {region}'s box, {bounds}")
    return box


def _read_date(value: object, refuse: Callable[[str], ObservationError]) -> date:
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            raise refuse(f"recorded: {value} is not a date such as 2026-11-30")
    if not isinstance(value, date):
        raise refuse(f"recorded: {value} is not a date such as 2026-11-30")
    if value > date.today():
        raise refuse(f"recorded: {value} is in the future")
    return value


def _read_years(
    value: object, refuse: Callable[[str], ObservationError], recorded: date
) -> tuple[int, int]:
    ok = (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        and value[0] < value[1]
    )
    if not ok:
        raise refuse(f"years: {value} is not [first, last], the first year before the last")
    if value[1] > recorded.year:
        raise refuse(f"years: the last, {value[1]}, is after it was recorded ({recorded})")
    return (value[0], value[1])
