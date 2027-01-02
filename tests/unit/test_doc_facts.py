"""Claims in the docs that went stale more than once, held to the code.

test_doc_commands.py checks the commands; these check prose. Each test is a
mistake the December 31, 2026 review found repeated: a crop list nobody updated
when coffee became a GAEZ crop, a path to a file that had gone, an option missing
from README's list, and example output with no date to say how old it is.
"""

import argparse
import re
from pathlib import Path

import pytest
import yaml

import groundshift.cli as cli

_ROOT = Path(__file__).parents[2]
_DOCS = [_ROOT / "README.md", *sorted((_ROOT / "docs").glob("*.md"))]
_CODE = [
    path
    for folder in ("groundshift", "scripts", "qgis_plugin")
    for path in sorted((_ROOT / folder).rglob("*.py"))
]
_CROPS = {
    path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
    for path in sorted((_ROOT / "crop_profiles").glob("*.yaml"))
}
_GAEZ_CROPS = {
    name for name, p in _CROPS.items() if "agro_climatic_constraints" in p["climate_envelope"]
}
_DATE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r" \d{1,2}, 20\d\d"
)

# What only a run's printed report has: its headings and its figures.
_OUTPUT = re.compile(
    r"^ *(cells|score|caveats|calibration anchors):|mean_?\w*=|confidence=|\(not scored\):$"
    r"|^alternatives where",
    re.MULTILINE,
)


def _name(path: Path) -> str:
    return path.relative_to(_ROOT).as_posix()


def _incomplete_crop_lists(text: str) -> list[str]:
    """Lists of GAEZ crops ("wheat, maize and cacao") that leave some of them out.

    A list is three or more crop names with only commas, "and" or "or" between
    them; one that also names a crop GAEZ's tables do not serve is about
    something else."""
    crop = "(?:" + "|".join(name.replace("_", " ") for name in _CROPS) + ")"
    between = r"(?:,? (?:and|or) |, )"
    flat = re.sub(r"[\s#\"]+", " ", text).lower()
    lists = re.findall(rf"\b{crop}(?:{between}{crop}){{2,}}\b", flat)
    return [
        found
        for found in lists
        if (named := set(re.findall(crop, found))) < _GAEZ_CROPS and len(named) >= 3
    ]


def test_the_crop_list_check_sees_a_missing_crop():
    assert _incomplete_crop_lists('For wheat,\n    # maize and cacao" it') == [
        "wheat, maize and cacao"
    ]
    assert _incomplete_crop_lists("wheat, maize, cacao and coffee") == []
    assert _incomplete_crop_lists("tea, cacao, maize, wine grape, olive, wheat") == []


@pytest.mark.parametrize("path", [*_DOCS, *_CODE], ids=_name)
def test_lists_of_gaez_crops_are_complete(path):
    assert _incomplete_crop_lists(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("doc", _DOCS, ids=_name)
def test_every_python_file_the_docs_name_exists(doc):
    files = ["/" + _name(p) for p in (*_CODE, *(_ROOT / "tests").rglob("*.py"))]
    named = re.findall(r"`([\w/]+\.py)(?:::\w+)?`", doc.read_text(encoding="utf-8"))
    assert [n for n in named if not any(f.endswith("/" + n) for f in files)] == []


def test_readme_lists_every_run_option():
    subparsers = next(
        a for a in cli.build_arg_parser()._actions if isinstance(a, argparse._SubParsersAction)
    )
    options = {
        option
        for action in subparsers.choices["run"]._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    row = next(line for line in readme.splitlines() if line.startswith("| CLI (`groundshift run"))
    assert options - set(re.findall(r"--[\w-]+", row)) == set()


def _undated_output(text: str) -> list[int]:
    """The line of every block showing a run's output with no date beside it: in the
    paragraph just before, or in brackets opening the paragraph just after. A date
    further off is some other run's."""
    lines = text.replace("\r\n", "\n").split("\n")
    fences = [i for i, line in enumerate(lines) if line.startswith("```")]
    undated = []
    for start, end in zip(fences[::2], fences[1::2], strict=True):
        block = "\n".join(lines[start + 1 : end])
        if lines[start] != "```" or not _OUTPUT.search(block):
            continue
        before = next((line for line in reversed(lines[:start]) if line), "")
        after = next((line for line in lines[end + 1 :] if line), "")
        bracket = after.split(")")[0] if after.startswith("(") else ""
        if not _DATE.search(before + "\n" + bracket):
            undated.append(start + 1)
    return undated


def test_the_date_check_sees_an_undated_block():
    block = "```\n  cells:   5 scored, 2 viable (score > 0)\n```\n"
    assert _undated_output(f"# Title\n\n{block}") == [3]
    assert _undated_output(f"Run January 1, 2027:\n\n{block}") == []
    assert _undated_output(f"{block}\n(January 1, 2027.)\n") == []
    # A date belongs to its own block, not to the next one or to later text.
    assert _undated_output(f"January 1, 2027:\n{block}\nAnd irrigated:\n\n{block}") == [8]
    assert _undated_output(f"{block}\nAn older run (January 1, 2027) differed.\n") == [1]


@pytest.mark.parametrize("doc", _DOCS, ids=_name)
def test_every_output_shown_says_when_it_was_run(doc):
    assert _undated_output(doc.read_text(encoding="utf-8")) == []
