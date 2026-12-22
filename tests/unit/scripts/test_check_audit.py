import json
import tomllib
from pathlib import Path

import pytest
import yaml

from scripts.check_audit import CODE, IGNORED, ROOT, Ignored, judge, main, reasons_broken

_PILLOW_CVE = {
    "id": "CVE-2026-137940",
    "fix_versions": [],
    "aliases": ["GHSA-rr9w-vmjp-9cg9"],
    "description": "ImageMath's integer divide and modulo operators ...",
}
_IGNORE = {
    "CVE-2026-137940": Ignored("pillow", "not reachable: we only encode PNGs", ("ImageMath",))
}


def _report(*vulns_by_package, skipped=("groundshift",)):
    """A pip-audit JSON report (pip-audit 2.10, --format json)."""
    deps = [{"name": name, "skip_reason": "editable"} for name in skipped]
    for name, version, vulns in vulns_by_package:
        deps.append({"name": name, "version": version, "vulns": list(vulns)})
    return {"dependencies": deps, "fixes": []}


def _fixed(vuln, *versions):
    return {**vuln, "fix_versions": list(versions)}


class TestJudge:
    def test_a_clean_report_passes(self):
        verdict = judge(_report(("pyyaml", "6.0.2", [])), {})
        assert verdict.problems == []

    def test_an_advisory_not_ignored_fails_naming_package_version_and_fix(self):
        vuln = _fixed({**_PILLOW_CVE, "id": "CVE-2026-1"}, "13.2.0")
        verdict = judge(_report(("pillow", "13.0.0", [vuln])), _IGNORE)
        assert len(verdict.problems) == 2  # this one, and the ignored one now unreported
        assert any(
            "pillow 13.0.0" in p and "CVE-2026-1" in p and "13.2.0" in p for p in verdict.problems
        )

    def test_an_ignored_advisory_without_a_fix_passes_and_says_why(self):
        verdict = judge(_report(("pillow", "13.0.0", [_PILLOW_CVE])), _IGNORE)
        assert verdict.problems == []
        assert any(
            "CVE-2026-137940" in line and "not reachable" in line for line in verdict.ignored
        )

    def test_an_ignore_matches_the_advisory_by_its_alias(self):
        as_ghsa = {**_PILLOW_CVE, "id": "GHSA-rr9w-vmjp-9cg9", "aliases": ["CVE-2026-137940"]}
        verdict = judge(_report(("pillow", "13.0.0", [as_ghsa])), _IGNORE)
        assert verdict.problems == []

    def test_an_ignored_advisory_with_a_fix_fails_saying_upgrade_and_remove_it(self):
        vuln = _fixed(_PILLOW_CVE, "13.1.0")
        verdict = judge(_report(("pillow", "13.0.0", [vuln])), _IGNORE)
        assert len(verdict.problems) == 1
        problem = verdict.problems[0]
        assert "13.1.0" in problem and "upgrade" in problem and "remove" in problem

    def test_an_ignored_advisory_no_longer_reported_fails_saying_remove_it(self):
        # Once a fixed Pillow is out, CI installs it and the advisory goes away:
        # the ignore must go too, or it would hide the same ID if it came back.
        verdict = judge(_report(("pillow", "13.1.0", [])), _IGNORE)
        assert len(verdict.problems) == 1
        assert "CVE-2026-137940" in verdict.problems[0]
        assert "no longer reported" in verdict.problems[0]

    def test_skipped_packages_are_not_vulnerabilities(self):
        verdict = judge(_report(("pyyaml", "6.0.2", []), skipped=("groundshift", "pip")), {})
        assert verdict.problems == []

    def test_a_report_that_audited_nothing_fails(self):
        verdict = judge({"dependencies": [], "fixes": []}, {})
        assert verdict.problems == ["pip-audit audited no packages"]


class TestMain:
    def _write(self, tmp_path, report):
        path = tmp_path / "audit.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    def test_passes_on_a_clean_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr("scripts.check_audit.IGNORED", {})
        assert main([str(self._write(tmp_path, _report(("pyyaml", "6.0.2", []))))]) == 0

    def test_judges_against_the_shipped_ignores(self, tmp_path, capsys):
        # With no ignores patched in, the shipped Pillow entry is judged too.
        assert main([str(self._write(tmp_path, _report(("pyyaml", "6.0.2", []))))]) == 1
        assert "CVE-2026-137940" in capsys.readouterr().out

    def test_fails_and_prints_each_problem(self, tmp_path, capsys):
        vuln = {**_PILLOW_CVE, "id": "CVE-2026-1"}
        path = self._write(tmp_path, _report(("pillow", "13.0.0", [vuln])))
        assert main([str(path)]) == 1
        assert "CVE-2026-1" in capsys.readouterr().out

    def test_prints_what_it_ignores_and_why(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr("scripts.check_audit.IGNORED", _IGNORE)
        path = self._write(tmp_path, _report(("pillow", "13.0.0", [_PILLOW_CVE])))
        assert main([str(path)]) == 0
        assert "not reachable" in capsys.readouterr().out

    @pytest.mark.parametrize("content", [None, "{not json", json.dumps({"fixes": []})])
    def test_fails_when_pip_audit_left_no_report(self, tmp_path, capsys, content):
        # pip-audit's own failure (network, resolver) must not pass as "clean".
        path = tmp_path / "audit.json"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        assert main([str(path)]) == 1
        assert "pip-audit" in capsys.readouterr().out


class TestReasonsStillHold:
    def _code(self, tmp_path, source):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "tiles.py").write_text(source, encoding="utf-8")
        return [tmp_path / "pkg"]

    def test_code_that_avoids_what_an_ignore_rules_out_passes(self, tmp_path):
        roots = self._code(tmp_path, "from PIL import Image\nImage.fromarray(a)\n")
        assert reasons_broken(_IGNORE, roots, exclude=tmp_path / "check_audit.py") == []

    def test_code_using_what_an_ignore_rules_out_breaks_its_reason(self, tmp_path):
        roots = self._code(tmp_path, "from PIL import ImageMath\n")
        problems = reasons_broken(_IGNORE, roots, exclude=tmp_path / "check_audit.py")
        assert len(problems) == 1
        assert "CVE-2026-137940" in problems[0] and "ImageMath" in problems[0]
        assert "tiles.py" in problems[0]

    def test_the_ignore_list_itself_is_not_counted(self, tmp_path):
        roots = self._code(tmp_path, "REASON = 'nothing uses ImageMath'\n")
        assert reasons_broken(_IGNORE, roots, exclude=roots[0] / "tiles.py") == []

    def test_main_fails_when_an_ignores_reason_no_longer_holds(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("scripts.check_audit.IGNORED", _IGNORE)
        monkeypatch.setattr("scripts.check_audit.ROOT", tmp_path)
        monkeypatch.setattr("scripts.check_audit.CODE", ("pkg",))
        self._code(tmp_path, "from PIL import ImageMath\n")
        report = tmp_path / "audit.json"
        report.write_text(json.dumps(_report(("pillow", "13.0.0", [_PILLOW_CVE]))), "utf-8")
        assert main([str(report)]) == 1
        assert "ImageMath" in capsys.readouterr().out


class TestShippedIgnores:
    def test_each_ignore_names_its_package_reason_and_the_code_it_rules_out(self):
        for advisory, ignored in IGNORED.items():
            assert ignored.package, advisory
            assert len(ignored.reason) > 40, advisory
            assert ignored.rules_out and all(ignored.rules_out), advisory

    def test_every_shipped_reason_holds_in_the_code(self):
        roots = [ROOT / name for name in CODE]
        assert all(root.is_dir() for root in roots)
        assert reasons_broken(IGNORED, roots, exclude=ROOT / "scripts" / "check_audit.py") == []

    def test_pillows_imagemath_advisory_is_ignored_until_fixed(self):
        assert IGNORED["CVE-2026-137940"].package == "pillow"
        assert "ImageMath" in IGNORED["CVE-2026-137940"].reason


def _workflows():
    return sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))


def _audit_steps():
    """Every workflow step that runs pip-audit, with its job."""
    steps = []
    for path in _workflows():
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values():
            for step in job["steps"]:
                if "pip-audit" in step.get("run", ""):
                    steps.append((job, step))
    return steps


class TestWorkflowAudit:
    def test_no_workflow_ignores_an_advisory_around_check_audit(self):
        # pip-audit 2.10 takes ignores only as --ignore-vuln (no environment
        # variable): one there would never expire and never be checked.
        for path in _workflows():
            assert "ignore-vuln" not in path.read_text(encoding="utf-8"), path.name

    def test_every_audit_is_judged_by_check_audit(self):
        # The step tolerates pip-audit's own exit code (it is 1 on any finding),
        # so without the judge an audit would always pass.
        steps = _audit_steps()
        assert steps
        for _, step in steps:
            run = step["run"]
            assert "--format json --output audit.json" in run
            assert "python -m scripts.check_audit audit.json" in run

    def test_the_audit_installs_every_optional_dependency_group(self):
        # A package CI does not install is never audited, so an advisory in it
        # is neither caught nor ignored.
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        extras = set(pyproject["project"]["optional-dependencies"])
        for job, _ in _audit_steps():
            installs = [s["run"] for s in job["steps"] if "pip install -e" in s.get("run", "")]
            assert len(installs) == 1
            spec = installs[0].split('".[', 1)[1].split(']"', 1)[0]
            assert set(spec.split(",")) >= extras


def test_root_is_the_repository():
    assert (ROOT / "pyproject.toml").is_file() and ROOT == Path(__file__).parents[3]
