"""Every command the docs show must be one the code accepts.

The README and docs/*.md show commands in ```bash blocks. A command that names
an option, crop, region or script that does not exist is caught here, without
running it: `groundshift run` lines go through the CLI's own parser, and
`python scripts/...` lines through the script's own, which stops there. (USAGE.md
once showed MBTiles and KMZ commands for scripts that have no command line at
all.) Whether the documented output is still what a run prints is a separate
check: rerun the commands on real data.
"""

import argparse
import re
import runpy
import shlex
import sys
from pathlib import Path

import pytest

import groundshift.cli as cli
from groundshift.regions.resolver import region_ids

_ROOT = Path(__file__).parents[2]
_DOCS = [_ROOT / "README.md", *sorted((_ROOT / "docs").glob("*.md"))]
_FENCE = re.compile(r"^```bash\s*$(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
_GROUNDSHIFT = ("groundshift ", "python -m groundshift ", "python -m groundshift.cli ")


def _commands() -> list[tuple[str, str]]:
    """(doc name, command) for every command line in a ```bash block: comments
    dropped and backslash continuations joined."""
    found = []
    for doc in _DOCS:
        text = doc.read_text(encoding="utf-8").replace("\r\n", "\n")
        for block in _FENCE.findall(text):
            for line in block.replace("\\\n", " ").splitlines():
                command = line.split(" #", 1)[0].strip()
                if command and not command.startswith("#"):
                    found.append((doc.name, command))
    return found


def _groundshift_args(command: str) -> list[str] | None:
    for prefix in _GROUNDSHIFT:
        if command.startswith(prefix):
            return shlex.split(command[len(prefix) :])
    return None


_RUNS = [(doc, c) for doc, c in _commands() if _groundshift_args(c) is not None]
_SCRIPTS = [
    (doc, c) for doc, c in _commands() if c.startswith(("python scripts/", "python -m scripts."))
]


def test_the_docs_show_commands_to_check():
    # A guard on the extraction itself: if the fences stop matching, every
    # parametrized test below would pass on an empty list.
    assert len(_RUNS) >= 20
    assert len(_SCRIPTS) >= 10


@pytest.mark.parametrize(("doc", "command"), _RUNS, ids=[f"{d}: {c}" for d, c in _RUNS])
def test_every_documented_groundshift_command_parses(doc, command, monkeypatch):
    # A manifest in the docs is the reader's own file, so its path cannot exist
    # here; every other --baseline value is checked as the CLI checks it.
    checked = cli._baseline_period
    monkeypatch.setattr(
        cli, "_baseline_period", lambda text: text if cli._is_manifest(text) else checked(text)
    )
    args = cli.build_arg_parser().parse_args(_groundshift_args(command))
    if args.command == "run":
        assert (_ROOT / "crop_profiles" / f"{args.crop}.yaml").exists(), args.crop
        assert args.region in region_ids(), args.region


def _script_path(command: str) -> Path:
    target = command.split()[1] if command.startswith("python scripts/") else command.split()[2]
    if command.startswith("python -m "):
        target = target.replace(".", "/") + ".py"
    return _ROOT / target


class _ParsedError(Exception):
    """The script's parser took the command; nothing after it runs."""


@pytest.mark.parametrize(("doc", "command"), _SCRIPTS, ids=[f"{d}: {c}" for d, c in _SCRIPTS])
def test_every_documented_script_command_parses(doc, command, monkeypatch):
    path = _script_path(command)
    assert path.exists(), f"{doc} names {path.relative_to(_ROOT)}, which does not exist"
    words = shlex.split(command)
    real = argparse.ArgumentParser.parse_args

    def parse_only(self, args=None, namespace=None):
        real(self, args, namespace)
        raise _ParsedError

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_only)
    monkeypatch.setattr(sys, "argv", [str(path), *words[3 if words[1] == "-m" else 2 :]])
    with pytest.raises(_ParsedError):
        runpy.run_path(str(path), run_name="__main__")
