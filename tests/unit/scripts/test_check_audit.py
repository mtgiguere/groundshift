import json

import pytest

from scripts.check_audit import IGNORED, Ignored, judge, main

_PILLOW_CVE = {
    "id": "CVE-2026-137940",
    "fix_versions": [],
    "aliases": ["GHSA-rr9w-vmjp-9cg9"],
    "description": "ImageMath's integer divide and modulo operators ...",
}
_IGNORE = {"CVE-2026-137940": Ignored("pillow", "not reachable: we only encode PNGs")}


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


class TestShippedIgnores:
    def test_each_ignore_names_its_package_and_reason(self):
        for advisory, ignored in IGNORED.items():
            assert ignored.package, advisory
            assert len(ignored.reason) > 40, advisory

    def test_pillows_imagemath_advisory_is_ignored_until_fixed(self):
        assert IGNORED["CVE-2026-137940"].package == "pillow"
        assert "ImageMath" in IGNORED["CVE-2026-137940"].reason
