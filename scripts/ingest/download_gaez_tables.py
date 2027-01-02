"""Download GAEZ v4's agro-climatic constraint tables, for the wetness and frost factor.

GAEZ v4 judges a crop's losses to pests, diseases, harvest quality and
workability as the moist growing period lengthens, and to early and late frost,
by look-up tables in Appendix 5-1 of its Model Documentation (FAO & IIASA 2021,
doi:10.4060/cb4744en): Tables A5-1.1 and A5-1.2 for rain-fed crops where the
mean annual temperature is above 20 °C and below 10 °C, A5-1.3 and A5-1.4 for
irrigated crops, A5-1.5 for frost. They are published as GAEZv4_Appendices.xlsx
in FAO's GAEZ v4 data repository. This script downloads the workbook to
data/gaez/ and writes the tables as two CSV files beside it, which
core/envelope/agro_climatic.py reads:

  gaez4_wetness_constraints.csv: regime, climate, crop, cycle, input,
      constraint (a-d), then the loss in % in each LGPagc class
  gaez4_frost_constraints.csv: crop, cycle, input (all), constraint (e), then
      the loss in % in each class of the frost-free period (days above 10 °C)

Names are tidied (spaces collapsed, "Maize( tropical" read as "Maize
(tropical"), cycles written without spaces ("35+105"), "n.a." left empty.

License: the GAEZ v4 documentation, appendix included, is CC BY-NC 4.0 (IIASA
copy): the files are downloaded for use, never committed (data/gaez/ is
gitignored). Cite as FAO & IIASA (2021), Global Agro-ecological Zones version 4
(GAEZ v4) Model Documentation.

Usage:
    python scripts/ingest/download_gaez_tables.py
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).parents[2] / "data" / "gaez"
WORKBOOK = "GAEZv4_Appendices.xlsx"
WETNESS_FILE = "gaez4_wetness_constraints.csv"
FROST_FILE = "gaez4_frost_constraints.csv"
URL = f"https://storage.googleapis.com/gaez-v4-data/data/documentation/{WORKBOOK}"

# Sheet: (regime, climate) of its losses.
WETNESS_SHEETS = {
    "A5-1.1": ("rainfed", "above_20c"),
    "A5-1.2": ("rainfed", "below_10c"),
    "A5-1.3": ("irrigated", "above_20c"),
    "A5-1.4": ("irrigated", "below_10c"),
}
FROST_SHEET = "A5-1.5"
WETNESS_BINS = ("0", "1-29", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
                "210-239", "240-269", "270-299", "300-329", "330-364", "365-", "365+")  # fmt: skip
FROST_BINS = ("0", "1-29", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
              "210-239", "240-269", "270-299", "300-329", "330-365")  # fmt: skip
_KEYS = ("crop", "cycle", "input", "constraint")
# The frost table gives one row for all input levels together (h+i+l).
_INPUTS = {"low": "low", "intermediate": "intermediate", "high": "high", "h+i+l": "all"}

# The workbook is read as the zipped XML an .xlsx is, with the standard library only.
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _column(ref: str) -> int:
    """0-based column of a cell reference such as 'AB12'."""
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + ord(ch.upper()) - 64
    return n - 1


def read_sheets(path: Path, names) -> dict[str, list[list[str]]]:
    """The named sheets of a workbook, each a list of rows of cell text, every
    cell in its own column (empty cells as "")."""
    out = {}
    with zipfile.ZipFile(path) as z:
        shared = ET.fromstring(z.read("xl/sharedStrings.xml"))
        strings = [
            "".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t"))
            for si in shared.findall("m:si", _NS)
        ]
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels}
        sheets = ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", _NS)
        for sheet in sheets:
            name = sheet.get("name")
            if name not in names:
                continue
            part = target[sheet.get(_REL_ID)].lstrip("/")
            part = part if part.startswith("xl/") else f"xl/{part}"
            rows = []
            for row in ET.fromstring(z.read(part)).iter(f"{{{_NS['m']}}}row"):
                cells = {}
                for c in row.findall("m:c", _NS):
                    v = c.find("m:v", _NS)
                    if v is None:
                        continue
                    text = strings[int(v.text)] if c.get("t") == "s" else v.text
                    cells[_column(c.get("r"))] = text
                width = max(cells, default=-1) + 1
                rows.append([cells.get(i, "") for i in range(width)])
            out[name] = rows
    return out


def _tidy(name: str) -> str:
    """A crop name with spaces collapsed and brackets spaced: 'Maize( tropical' becomes
    'Maize (tropical'."""
    name = re.sub(r"\s*\(\s*", " (", name)
    name = re.sub(r"\s*\)", ")", name)
    return re.sub(r"\s+", " ", name).strip()


def _value(text: str) -> str:
    """A loss in % written plainly ('10.0' becomes '10'); "" for n.a. or blank.
    Any other text that is not a number raises ValueError."""
    text = text.strip()
    if text.lower() in ("n.a.", "na", ""):
        return ""
    number = float(text)
    return f"{number:g}"


def _table_rows(rows: list[list[str]], bins) -> list[dict]:
    """Rows of an Appendix 5-1 sheet: crop and cycle carried down to the rows
    that leave them blank."""
    try:
        start = next(i for i, r in enumerate(rows) if "Common name" in r)
    except StopIteration:
        raise ValueError("No header row with 'Common name': not an Appendix 5-1 sheet.") from None
    header = rows[start]
    crop_col = header.index("Common name")
    input_col = header.index("Input level")
    type_col = header.index("Constraint type")
    out, crop, cycle = [], None, None
    for raw in rows[start + 1 :]:
        r = [c.strip() for c in raw] + [""] * (type_col + 1 + len(bins))
        constraint = r[type_col].lower()
        if constraint not in ("a", "b", "c", "d", "e"):
            continue
        # GAEZ repeats a crop's name on its later rows, with the cycle left blank.
        if r[crop_col] and _tidy(r[crop_col]) != crop:
            crop, cycle = _tidy(r[crop_col]), None
        # The cycle fills the columns between the crop's name and the input level.
        parts = "".join(r[crop_col + 1 : input_col]).replace(" ", "")
        if parts:
            cycle = parts
        values = r[type_col + 1 : type_col + 1 + len(bins)]
        row = {
            "crop": crop,
            "cycle": cycle,
            "input": _INPUTS[r[input_col].lower()],
            "constraint": constraint,
        }
        row.update({b: _value(v) for b, v in zip(bins, values, strict=True)})
        out.append(row)
    return out


def wetness_rows(rows: list[list[str]], regime: str, climate: str) -> list[dict]:
    """The rows of one of Tables A5-1.1 to A5-1.4, tagged with its regime and climate."""
    return [{"regime": regime, "climate": climate, **r} for r in _table_rows(rows, WETNESS_BINS)]


def frost_rows(rows: list[list[str]]) -> list[dict]:
    """The rows of Table A5-1.5."""
    return _table_rows(rows, FROST_BINS)


def _write(path: Path, fields, rows) -> None:
    # A temporary name first, so a write cut short never looks complete.
    partial = path.with_name(path.name + ".part")
    with open(partial, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def extract_tables(workbook: Path, dest_dir: Path) -> None:
    """Write the wetness and frost tables of a GAEZ v4 appendix workbook as CSV."""
    sheets = read_sheets(workbook, [*WETNESS_SHEETS, FROST_SHEET])
    wet = []
    for name, (regime, climate) in WETNESS_SHEETS.items():
        wet += wetness_rows(sheets[name], regime, climate)
    dest_dir.mkdir(parents=True, exist_ok=True)
    _write(dest_dir / WETNESS_FILE, ("regime", "climate", *_KEYS, *WETNESS_BINS), wet)
    _write(dest_dir / FROST_FILE, (*_KEYS, *FROST_BINS), frost_rows(sheets[FROST_SHEET]))


# ---------------------------------------------------------------------------
# I/O boundary — not unit-tested
# ---------------------------------------------------------------------------


def download_gaez_tables(dest_dir: Path = DATA_DIR) -> None:
    """Download the GAEZ v4 appendix workbook, if missing, and write its tables."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    workbook = dest_dir / WORKBOOK
    if workbook.exists():
        print(f"{WORKBOOK} already present at {dest_dir} — skipping download.")
    else:
        print(f"Downloading {WORKBOOK} ...")
        # A temporary name first, so an interrupted download never looks complete.
        partial = dest_dir / (WORKBOOK + ".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(workbook)
    extract_tables(workbook, dest_dir)
    print(f"  -> {dest_dir / WETNESS_FILE}\n  -> {dest_dir / FROST_FILE}")


if __name__ == "__main__":
    # No options; the parser answers --help, and refuses what it does not know,
    # before anything is downloaded.
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip()).parse_args()
    download_gaez_tables()
