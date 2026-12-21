"""
Unit tests for the GAEZ v4 agro-climatic constraint tables ingest's pure helpers.

The workbook here is built in the test with made-up numbers in the layout of
GAEZ's Appendix 5-1 sheets; the download itself (I/O boundary) is not tested.
"""

import csv
import zipfile
from xml.sax.saxutils import escape

import pytest

from scripts.ingest.download_gaez_tables import (
    FROST_FILE,
    WETNESS_FILE,
    extract_tables,
    frost_rows,
    read_sheets,
    wetness_rows,
)

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

_WET_BINS = ["0", "1-29'", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
             "210-239", "240-269", "270-299", "300-329", "330-364", "365-", "365+"]  # fmt: skip
_FROST_BINS = ["0", "1-29'", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
               "210-239", "240-269", "270-299", "300-329", "330-365"]  # fmt: skip


def _wet_sheet(title: str) -> list[list[str]]:
    head = ["", "Common name", "Growth Cycle", "", "", "Input level", "Constraint type"]
    row = lambda crop, a, plus, b, inp, ct, v: ["", crop, a, plus, b, inp, ct] + v  # noqa: E731
    return [
        ["", "Appendix 5-1  Agro-climatic constraints "],
        ["", title],
        ["", "", "", "", "", "", "", "Wetness indicator LGPagc (days)"],
        head + _WET_BINS,
        row("Winter wheat", "35", "+", "105", "Low", "a", [str(i) for i in range(15)]),
        row("Winter wheat", "", "", "", "Low", "b", ["5"] * 15),
        row("Maize( tropical highland  cultivars)", "", "", "120", "High", "b", ["25"] * 15),
        row("", "", "", "", "High", "c", ["n.a."] * 15),
        row("", "", "", "150", "High", "b", ["50"] * 15),
    ]


def _frost_sheet() -> list[list[str]]:
    head = ["", "Common name", "Growth Cycle", "", "", "Input level", "Constraint type"]
    return [
        ["", "Appendix 5-1  Agro-climatic constraints "],
        ["", "Table A5-1.5    Agro-climatic constraints of early and late frost"],
        head + _FROST_BINS,
        ["", "Spring wheat ", "", "", "105", "H+I+L", "e"] + ["100", "138", "-13"] + ["0"] * 10,
        ["", "Maize (tropical lowland  cultivars)", "", "", "90", "H+I+L", "e"] + ["n.a."] * 13,
    ]


def _column(i: int) -> str:
    name = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def _write_xlsx(path, sheets: dict[str, list[list[str]]]) -> None:
    """A minimal workbook: every cell a shared string, as GAEZ's text cells are."""
    strings: list[str] = []

    def index(text: str) -> int:
        if text not in strings:
            strings.append(text)
        return strings.index(text)

    xml_sheets = []
    for rows in sheets.values():
        body = []
        for r, row in enumerate(rows, start=1):
            cells = "".join(
                f'<c r="{_column(c)}{r}" t="s"><v>{index(v)}</v></c>'
                for c, v in enumerate(row)
                if v != ""
            )
            body.append(f'<row r="{r}">{cells}</row>')
        xml_sheets.append(
            f'<worksheet xmlns="{_MAIN}"><sheetData>{"".join(body)}</sheetData></worksheet>'
        )
    shared = "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
    names = list(sheets)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{_MAIN}">{shared}</sst>')
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{_MAIN}" xmlns:r="{_RELS}"><sheets>'
            + "".join(
                f'<sheet name="{n}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
                for i, n in enumerate(names)
            )
            + "</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i + 1}" Target="worksheets/sheet{i + 1}.xml"/>'
                for i in range(len(names))
            )
            + "</Relationships>",
        )
        for i, xml in enumerate(xml_sheets):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", xml)


@pytest.fixture
def workbook(tmp_path):
    path = tmp_path / "appendices.xlsx"
    _write_xlsx(
        path,
        {
            "Readme": [["", "Tables in the appendices"]],
            "A5-1.1": _wet_sheet("Table A5-1.1 rain-fed, mean annual temperature > 20oC"),
            "A5-1.2": _wet_sheet("Table A5-1.2 rain-fed, mean annual temperature < 10oC"),
            "A5-1.3": _wet_sheet("Table A5-1.3 irrigated, mean annual temperature > 20oC"),
            "A5-1.4": _wet_sheet("Table A5-1.4 irrigated, mean annual temperature < 10oC"),
            "A5-1.5": _frost_sheet(),
        },
    )
    return path


def test_sheets_are_read_by_name_with_cells_in_their_columns(workbook):
    sheets = read_sheets(workbook, ["A5-1.5"])
    assert list(sheets) == ["A5-1.5"]
    header = sheets["A5-1.5"][2]
    assert header[1] == "Common name" and header[5] == "Input level"
    # An empty cell keeps its place: the cycle sits in the fifth column.
    assert sheets["A5-1.5"][3][4] == "105"


def test_wetness_rows_carry_crop_and_cycle_down_and_tidy_their_names(workbook):
    rows = wetness_rows(read_sheets(workbook, ["A5-1.1"])["A5-1.1"], "rainfed", "above_20c")
    keys = [(r["crop"], r["cycle"], r["input"], r["constraint"]) for r in rows]
    assert keys == [
        ("Winter wheat", "35+105", "low", "a"),
        ("Winter wheat", "35+105", "low", "b"),
        ("Maize (tropical highland cultivars)", "120", "high", "b"),
        ("Maize (tropical highland cultivars)", "120", "high", "c"),
        ("Maize (tropical highland cultivars)", "150", "high", "b"),
    ]
    assert rows[0]["regime"] == "rainfed" and rows[0]["climate"] == "above_20c"
    assert [rows[0][b] for b in ("0", "1-29", "365-", "365+")] == ["0", "1", "13", "14"]


def test_not_applicable_is_left_empty(workbook):
    rows = wetness_rows(read_sheets(workbook, ["A5-1.1"])["A5-1.1"], "rainfed", "above_20c")
    assert rows[3]["0"] == "" and rows[3]["365+"] == ""


def test_frost_rows_keep_gaez_values_beyond_0_to_100_for_interpolation(workbook):
    rows = frost_rows(read_sheets(workbook, ["A5-1.5"])["A5-1.5"])
    assert [(r["crop"], r["cycle"], r["input"]) for r in rows] == [
        ("Spring wheat", "105", "all"),
        ("Maize (tropical lowland cultivars)", "90", "all"),
    ]
    assert [rows[0][b] for b in ("0", "1-29", "30-59", "330-365")] == ["100", "138", "-13", "0"]
    assert rows[1]["0"] == ""


def test_the_tables_are_written_as_two_csv_files(workbook, tmp_path):
    out = tmp_path / "out"
    extract_tables(workbook, out)
    with open(out / WETNESS_FILE, newline="", encoding="utf-8") as f:
        wet = list(csv.DictReader(f))
    with open(out / FROST_FILE, newline="", encoding="utf-8") as f:
        frost = list(csv.DictReader(f))
    # Four sheets of five rows: rain-fed and irrigated, above 20 °C and below 10 °C.
    assert len(wet) == 20
    assert {(r["regime"], r["climate"]) for r in wet} == {
        ("rainfed", "above_20c"), ("rainfed", "below_10c"),
        ("irrigated", "above_20c"), ("irrigated", "below_10c"),
    }  # fmt: skip
    assert len(frost) == 2


def test_a_sheet_without_its_header_is_refused(tmp_path):
    path = tmp_path / "bad.xlsx"
    _write_xlsx(path, {"A5-1.1": [["", "something else"]]})
    with pytest.raises(ValueError, match="Common name"):
        wetness_rows(read_sheets(path, ["A5-1.1"])["A5-1.1"], "rainfed", "above_20c")
