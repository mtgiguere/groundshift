"""Land tenure insecurity, nationally, from Prindex.

Prindex (prindex.net) asks adults how likely it is that they could lose the
right to use their home or other property against their will in the next five
years. The share answering "likely" or "very likely" about at least one
property is computed per country by scripts/ingest/download_land_tenure.py,
which reproduces Prindex's published figures (23% of adults across its 108
countries; Madagascar 19%).

It is a national figure over all adults and all property, not farmland only:
context for a decision, not a measure of any one farm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from groundshift.regions.resolver import Country

FILENAME = "prindex_2024_national.json"
INGEST_COMMAND = "python scripts/ingest/download_land_tenure.py"


@dataclass(frozen=True)
class ContextBlock:
    """A cited heading saying what is measured, then one short line per place."""

    heading: str
    lines: list[str]


class LandTenureContext:
    """Prindex's national shares, read from data_dir/prindex_2024_national.json."""

    def __init__(self, data_dir: Path) -> None:
        self._path = Path(data_dir) / FILENAME

    def block(self, countries: list[Country]) -> ContextBlock:
        """The share for each country, in the order given; a country Prindex did not
        survey says so. Raises FileNotFoundError, naming the ingest command, without
        the file."""
        if not self._path.exists():
            raise FileNotFoundError(f"{self._path} not found: run {INGEST_COMMAND}")
        data = json.loads(self._path.read_text(encoding="utf-8"))
        heading = (
            "land tenure: adults who think it likely they could lose the right to use their "
            "home or other property against their will in the next five years "
            f"({data['source']}, {data['license']}; national, not farmland only)"
        )
        lines = []
        for country in countries:
            entry = data["countries"].get(country.iso3)
            if entry is None:
                lines.append(f"{country.name}: not surveyed")
            else:
                lines.append(
                    f"{country.name}: {entry['insecure']:.0%} ({entry['adults']} adults surveyed)"
                )
        return ContextBlock(heading, lines)
