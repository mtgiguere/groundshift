"""Every data file Groundshift opens is opened in a `with` block, so it is closed.

A file left open is closed at interpreter shutdown, and on Windows that printed
a blank "Error in sys.excepthook" pair per file at the end of every CLI run.
The autouse check in conftest.py catches files still open after a test; this
catches readers whose results a test drops before that check runs.
"""

import ast
from pathlib import Path

_PACKAGE = Path(__file__).parents[2] / "groundshift"
_OPENERS = {"open_dataset", "open_dataarray", "open_rasterio", "open_mfdataset"}


def _unclosed_opens(source: str) -> list[int]:
    tree = ast.parse(source)
    in_with = {
        id(item.context_expr)
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        for item in node.items
    }
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _OPENERS
        and id(node) not in in_with
    ]


def test_the_check_finds_an_open_outside_a_with_block():
    assert _unclosed_opens("import xarray as xr\nds = xr.open_dataset('a.nc')\n") == [2]
    assert (
        _unclosed_opens("import xarray as xr\nwith xr.open_dataset('a.nc') as ds:\n    pass\n")
        == []
    )


def test_every_data_file_is_opened_in_a_with_block():
    offenders = {
        str(path.relative_to(_PACKAGE.parent)): lines
        for path in sorted(_PACKAGE.rglob("*.py"))
        if (lines := _unclosed_opens(path.read_text(encoding="utf-8")))
    }
    assert offenders == {}
