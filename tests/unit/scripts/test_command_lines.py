"""Every script's --help prints and stops: it downloads nothing, and it prints on a
Windows console too, whose piped output is cp1252."""

import io
import runpy
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).parents[3] / "scripts"
_SCRIPTS = sorted(
    p
    for p in [*_SCRIPTS_DIR.glob("*.py"), *(_SCRIPTS_DIR / "ingest").glob("*.py")]
    if p.name != "__init__.py"
)


def test_the_scripts_are_found():
    assert len(_SCRIPTS) >= 20


@pytest.mark.parametrize("script", _SCRIPTS, ids=[p.stem for p in _SCRIPTS])
def test_help_prints_and_does_nothing_else(script, monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError(f"{script.name} --help went to the network")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    monkeypatch.setattr(urllib.request, "urlretrieve", refused)
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    out.flush()
    assert stopped.value.code == 0
    assert out.buffer.getvalue().startswith(b"usage:")
