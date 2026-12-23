"""Judge a pip-audit report against the advisories we knowingly ignore.

CI runs pip-audit with no ignores and hands its JSON report here, so an
ignore cannot outlive its reason:

- an advisory not listed in IGNORED fails the build;
- a listed advisory that now has a fixed release fails it too: upgrade, then
  remove the entry;
- a listed advisory pip-audit no longer reports fails it: remove the entry,
  or it would hide the same advisory if it came back;
- code that uses what an entry rules out fails it: the reason no longer holds.

Each entry says why the advisory cannot reach Groundshift and names the code
that reason rules out (`rules_out`: text that must not appear in the Python
under CODE). Add one only with that reason checked, one advisory at a time;
an advisory whose reason cannot be put that way is not one to ignore.

Usage (CI): pip-audit --skip-editable --format json --output audit.json
            python -m scripts.check_audit audit.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ("groundshift", "scripts", "qgis_plugin")  # what ships or runs, not tests


@dataclass(frozen=True)
class Ignored:
    """An advisory ignored on purpose: its package, why it cannot reach Groundshift,
    and the text whose appearance in CODE would mean that reason no longer holds."""

    package: str
    reason: str
    rules_out: tuple[str, ...]


IGNORED: dict[str, Ignored] = {
    "CVE-2026-137940": Ignored(
        "pillow",
        "GHSA-rr9w-vmjp-9cg9: Pillow's ImageMath divide and modulo crash on "
        'INT32_MIN / -1 in an "I"-mode image; every release through 13.0.0 is '
        "affected. Not reachable: Pillow only encodes our own RGBA arrays as PNG "
        "(scripts/export_mbtiles.py); nothing reads an outside image or uses ImageMath.",
        ("ImageMath",),
    ),
}


@dataclass
class Verdict:
    """What the check found: any problem fails the build; ignored advisories are
    printed for the record."""

    problems: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


def _match(vuln: dict, ignored: dict[str, Ignored]) -> str | None:
    """The IGNORED key this advisory goes by, under its id or an alias."""
    for name in [vuln["id"], *vuln.get("aliases", [])]:
        if name in ignored:
            return name
    return None


def judge(report: dict, ignored: dict[str, Ignored]) -> Verdict:
    """A pip-audit JSON report judged against the ignores, by every rule in the module
    docstring but the last (reasons_broken checks that one)."""
    verdict = Verdict()
    # Packages pip-audit skipped (Groundshift itself, editable) carry no "vulns".
    audited = [dep for dep in report["dependencies"] if "vulns" in dep]
    if not audited:
        verdict.problems.append("pip-audit audited no packages")
        return verdict
    seen = set()
    for dep in audited:
        where = f"{dep['name']} {dep['version']}"
        for vuln in dep["vulns"]:
            fixes = ", ".join(vuln.get("fix_versions", []))
            key = _match(vuln, ignored)
            if key is None:
                fix = f"fixed in {fixes}" if fixes else "no fixed release yet"
                verdict.problems.append(f"{where}: {vuln['id']} ({fix})")
            elif fixes:
                seen.add(key)
                verdict.problems.append(
                    f"{where}: {key} is fixed in {fixes}: upgrade {dep['name']} (raise its "
                    f"floor in pyproject.toml) and remove the ignore in scripts/check_audit.py"
                )
            else:
                seen.add(key)
                verdict.ignored.append(f"{where}: {key} ignored, no fix yet. {ignored[key].reason}")
    for key in ignored.keys() - seen:
        verdict.problems.append(
            f"{key} ({ignored[key].package}) is no longer reported: remove the ignore in "
            f"scripts/check_audit.py"
        )
    return verdict


def reasons_broken(ignored: dict[str, Ignored], roots: list[Path], exclude: Path) -> list[str]:
    """Where the code now uses what an ignore's reason rules out."""
    problems = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if path.resolve() == exclude.resolve():
                continue
            source = path.read_text(encoding="utf-8")
            for key, entry in ignored.items():
                for text in entry.rules_out:
                    if text in source:
                        problems.append(
                            f"{key} ({entry.package}) is ignored because nothing uses "
                            f"{text}, but {path.relative_to(root.parent).as_posix()} does: "
                            f"its reason no longer holds"
                        )
    return problems


def main(argv: list[str]) -> int:
    """Judge the report at argv[0] and the code; 1 if there is any problem or no report."""
    path = Path(argv[0])
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        report["dependencies"]  # only to check it is a pip-audit report
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"No pip-audit report to judge at {path} ({error!r}): did pip-audit run?")
        return 1
    verdict = judge(report, IGNORED)
    verdict.problems += reasons_broken(IGNORED, [ROOT / name for name in CODE], Path(__file__))
    for line in verdict.ignored:
        print(f"ignored: {line}")
    for line in verdict.problems:
        print(f"PROBLEM: {line}")
    if not verdict.problems:
        print("pip-audit: no vulnerabilities beyond the ignores above")
    return 1 if verdict.problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
