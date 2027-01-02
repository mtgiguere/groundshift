"""The one command that runs every check: no failure is lost, whichever check it is in."""

import re
import subprocess
from pathlib import Path

import pytest

from scripts import check

_CI = Path(__file__).parents[3] / ".github" / "workflows" / "ci.yml"


@pytest.fixture
def runs(monkeypatch):
    """Each command asked for, with its environment; codes sets what a tool returns."""
    seen, codes = [], {}

    def fake(command, cwd, env):
        seen.append((command[2:], env))
        code = next((c for word, c in codes.items() if word in command), 0)
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(check.subprocess, "run", fake)
    return seen, codes


def test_every_check_runs_by_default(runs, capsys):
    assert check.main([]) == 0
    assert [command for command, _ in runs[0]] == list(check.CHECKS.values())
    assert capsys.readouterr().out.endswith("format: passed\nlint: passed\ntests: passed\n")


@pytest.mark.parametrize(
    ("word", "name"), [("format", "format"), ("check", "lint"), ("pytest", "tests")]
)
def test_one_failure_fails_the_command_and_the_rest_still_run(runs, capsys, word, name):
    seen, codes = runs
    codes[word] = 2
    assert check.main([]) == 1
    assert len(seen) == 3
    assert capsys.readouterr().out.count("FAILED") == 1
    assert check.main([name]) == 1


def test_no_tests_collected_is_a_failure(runs):
    runs[1]["pytest"] = 5
    assert check.main(["tests"]) == 1


def test_only_the_checks_named_run(runs):
    assert check.main(["lint"]) == 0
    assert [command for command, _ in runs[0]] == [check.CHECKS["lint"]]


def test_an_unknown_check_is_refused(runs, capsys):
    with pytest.raises(SystemExit):
        check.main(["lnit"])
    assert "no check named lnit" in capsys.readouterr().err
    assert runs[0] == []


def test_another_programs_proj_is_left_out(runs, monkeypatch):
    monkeypatch.setenv("PROJ_LIB", "C:/postgis/proj")
    check.main(["tests"])
    assert "PROJ_LIB" not in runs[0][0][1]


def test_ci_runs_every_check_through_this_script_on_windows_too():
    ci = _CI.read_text(encoding="utf-8")
    named = re.findall(r"python -m scripts\.check ([a-z ]+)", ci)
    assert sorted(" ".join(named).split()) == sorted(check.CHECKS)
    assert "windows-latest" in ci
