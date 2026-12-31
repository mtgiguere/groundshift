"""Check the field observation files and say what they hold.

Reads field_observations/ and its local/ folder with the format's checks
(core/observations/field_observations.py). A file the format refuses stops it,
naming the file, the record and why. Otherwise it prints each file's records,
counted by what was seen.

Usage:
    python -m scripts.check_field_observations [--folder field_observations]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from groundshift.core.observations.field_observations import ObservationError, load_observations
from groundshift.models.field_observation import FieldObservation

_FOLDER = Path(__file__).parents[1] / "field_observations"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def summary(observations: list[FieldObservation]) -> list[str]:
    """What the files hold: one line for all, then one for each file."""
    if not observations:
        return ["No field observations yet: field_observations/TEMPLATE.yaml says how to add some."]
    files: dict[Path, list[FieldObservation]] = {}
    for obs in observations:
        files.setdefault(obs.file, []).append(obs)
    local = sum(1 for records in files.values() if records[0].local)
    head = f"{_count(len(observations), 'record')} in {_count(len(files), 'file')}"
    lines = [f"{head}, {local} of them local (never committed):" if local else f"{head}:"]
    for path, records in files.items():
        first = records[0]
        where = "  local" if first.local else ""
        counts = ", ".join(f"{seen} {n}" for seen, n in Counter(r.seen for r in records).items())
        lines.append(
            f"  {first.region}  {path.name}  {first.contributor}  {first.licence}{where}  "
            f"{_count(len(records), 'record')}: {counts}"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=_FOLDER)
    args = parser.parse_args(argv)
    try:
        observations = load_observations(args.folder)
    except ObservationError as exc:
        raise SystemExit(f"Refused: {exc}")
    print("\n".join(summary(observations)))


if __name__ == "__main__":
    main()
