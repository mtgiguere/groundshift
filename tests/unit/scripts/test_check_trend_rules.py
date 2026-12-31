"""The zone trend rules measured without ground truth (scripts/check_trend_rules.py)."""

import numpy as np
import xarray as xr

from groundshift.core.opportunity.zone_confidence import GAINING
from groundshift.models.describe_result import DescribeResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult
from scripts.check_trend_rules import Zone, false_alarms, measure, report

YEARS = np.arange(1985, 2024)
Y, X = np.array([10.5, 9.5]), np.array([35.5, 36.5])


def _describe(per_year_by_correction) -> DescribeResult:
    """Two zone cells rising by each correction's rate through seeded noise; the
    other two flat."""
    rng = np.random.default_rng(5)
    noise = 0.01 * rng.normal(size=YEARS.size)
    stack = []
    for per_year in per_year_by_correction.values():
        cells = np.full((YEARS.size, 2, 2), 0.3)
        cells[:, 0, :] = (0.4 + per_year * (YEARS - YEARS[0]) + noise)[:, None]
        stack.append(cells)
    yearly = xr.DataArray(
        np.stack(stack),
        dims=("correction", "year", "y", "x"),
        coords={"correction": list(per_year_by_correction), "year": YEARS, "y": Y, "x": X},
        attrs={"harmonize": "region"},
    )
    from groundshift.core.imagery.trend import ols_slope

    slope = ols_slope(yearly.sel(correction="region", drop=True).rename(year="time"))
    score = xr.DataArray(np.full((2, 2), 0.5), dims=("y", "x"), coords={"y": Y, "x": X})
    return DescribeResult(
        suitability=SuitabilityResult(score=score, confidence=score),
        trend=TrendResult(slope=slope, yearly=yearly),
    )


ZONE = Zone(
    "opportunity ssp245 2021-2040",
    xr.DataArray(
        np.array([[True, True], [False, False]]), dims=("y", "x"), coords={"y": Y, "x": X}
    ),
    GAINING,
)


class TestMeasure:
    def test_a_real_trend_agrees_and_shuffled_years_rarely_do_but_for_the_sign(self):
        describe = _describe({"region": 0.003, "roy2016": 0.0028, "none": 0.0035})
        (m,) = measure(describe, [ZONE], shuffles=300, seed=0)
        assert m.cells == 2
        assert all(m.agrees.values())
        assert 0.35 < m.chance["sign"] < 0.65  # a coin
        assert m.chance["significance"] < 0.12
        assert m.chance["size"] < m.chance["sign"]

    def test_each_rules_answer_under_each_correction(self):
        # The uncorrected sensors brown the zone; both corrections green it.
        describe = _describe({"region": 0.003, "roy2016": 0.0028, "none": -0.003})
        (m,) = measure(describe, [ZONE], shuffles=10)
        assert list(m.by_correction) == ["region", "roy2016", "none"]
        assert m.by_correction["region"]["sign"] and m.by_correction["roy2016"]["sign"]
        assert not m.by_correction["none"]["sign"]

    def test_without_both_corrections_the_floor_rules_are_left_out(self):
        describe = _describe({"region": 0.003, "none": 0.003})
        (m,) = measure(describe, [ZONE], shuffles=10)
        assert list(m.agrees) == ["sign", "significance"]


def test_the_report_gives_each_zone_and_each_rule(capsys):
    describe = _describe({"region": 0.003, "roy2016": 0.0028, "none": -0.003})
    report(measure(describe, [ZONE], shuffles=20), "region", 0.05, 20)
    out = capsys.readouterr().out
    assert "opportunity ssp245 2021-2040  2 cells  trend +0.0028" in out
    assert "by correction ++." in out
    assert "Over the 1 zones with cells:" in out
    assert "sign         agrees in 1; chance" in out
    assert "agrees by correction: region 1, roy2016 1, none 0" in out
    assert "the answer turns with the correction in 1" in out


def test_a_zone_with_no_cells_is_left_out_of_the_summary(capsys):
    describe = _describe({"region": 0.003, "roy2016": 0.0028, "none": 0.003})
    empty = Zone("loss        ssp245 2021-2040", ZONE.mask & False, -1)
    report(measure(describe, [ZONE, empty], shuffles=20), "region", 0.05, 20)
    out = capsys.readouterr().out
    assert "loss        ssp245 2021-2040  0 cells: nothing to judge" in out
    assert "Over the 1 zones with cells:" in out
    assert "sign         agrees in 1; chance 0.0%-" not in out  # its 0% left out


class TestFalseAlarms:
    def test_each_version_of_the_test_is_measured(self):
        rates = false_alarms(0.0, trials=400, seed=1)
        assert set(rates) == {
            "Mann-Kendall",
            "Hamed and Rao as published",
            "Groundshift's",
            "published variance negative",
        }
        assert all(0 <= share <= 1 for share in rates.values())

    def test_groundshifts_version_raises_fewer_false_alarms_than_the_published_one(self):
        rates = false_alarms(0.0, trials=600, seed=1)
        assert rates["Groundshift's"] < rates["Hamed and Rao as published"]


class TestAgainstFieldObservations:
    """--observations: each rule read against what people on the ground saw."""

    _YEARS = np.arange(2000, 2020)

    def _yearly(self):
        rising = 0.4 + 0.004 * (self._YEARS - self._YEARS[0])
        cells = np.broadcast_to(rising[:, None, None], (self._YEARS.size, 2, 2))
        return xr.DataArray(
            np.stack([cells, cells - 0.0005 * (self._YEARS - 2000)[:, None, None]]),
            dims=("correction", "year", "y", "x"),
            coords={
                "correction": ["region", "roy2016"],
                "year": self._YEARS,
                "y": [6.05, 5.95],
                "x": [38.15, 38.25],
            },
            attrs={"harmonize": "region"},
        )

    def _write(self, folder, region, records):
        import yaml

        (folder / region).mkdir(parents=True, exist_ok=True)
        content = {"contributor": "A Union", "licence": "CC-BY-4.0", "observations": records}
        (folder / region / "a-union.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")

    def _record(self, record_id, seen, years, bbox=(38.1, 5.9, 38.3, 6.1)):
        return {
            "id": record_id,
            "area": {"bbox": list(bbox)},
            "years": list(years),
            "seen": seen,
            "how_known": "published_study",
            "recorded": "2026-12-01",
            "source": "A study",
        }

    def test_the_regions_records_are_checked_against_its_yearly_ndvi(self, tmp_path):
        from scripts.check_trend_rules import observation_checks

        self._write(tmp_path, "ethiopia", [self._record("up", "greening", (2000, 2019))])
        self._write(
            tmp_path, "colombia", [self._record("co", "greening", (2000, 2019), (-75, 2, -74, 3))]
        )

        yearly = self._yearly()

        class Landsat:
            def fetch(self, variable, region, time_range):
                assert variable == "ndvi_years"
                return yearly

        harmonize, checks = observation_checks("ethiopia", 0.05, tmp_path, Landsat())
        assert harmonize == "region"
        assert [c.observation.id for c in checks] == ["up"]
        assert checks[0].verdicts["significance"] == "greening"

    def test_the_report_gives_each_record_then_each_rule(self, capsys):
        from datetime import date
        from pathlib import Path

        from groundshift.core.observations.rule_check import check_record
        from groundshift.models.bounding_box import BoundingBox
        from groundshift.models.field_observation import FieldObservation
        from scripts.check_trend_rules import report_observations

        def record(record_id, seen, years):
            return FieldObservation(
                id=record_id, region="ethiopia", contributor="A Union", licence="CC-BY-4.0",
                file=Path("a-union.yaml"), local=False, area=BoundingBox(38.1, 5.9, 38.3, 6.1),
                years=years, seen=seen, how_known="published_study",
                recorded=date(2026, 12, 1), source="A study",
            )  # fmt: skip

        rules = ("sign", "significance")
        checks = [
            check_record(self._yearly(), record("up", "greening", (2000, 2019)), rules, 0.05),
            check_record(self._yearly(), record("down", "browning", (2000, 2019)), rules, 0.05),
            check_record(self._yearly(), record("short", "greening", (2016, 2019)), rules, 0.05),
        ]
        report_observations(checks, "ethiopia", "region", 0.05)
        assert capsys.readouterr().out.splitlines() == [
            "Field observations against the trend rules, ethiopia: each record's own years,",
            "the trend under the region correction, significance at alpha 0.05.",
            "",
            "  a-union: up  greening 2000-2019  4 cells, 20 years  trend +0.00400/yr  "
            "floor 0.00050  p 0.000",
            "      sign greening, significance greening",
            "  a-union: down  browning 2000-2019  4 cells, 20 years  trend +0.00400/yr  "
            "floor 0.00050  p 0.000",
            "      sign greening, significance greening",
            "  a-union: short  greening 2016-2019  not judged: 4 Landsat years in 2016-2019; "
            "the rules need 10",
            "",
            "Over 2 records of change and 0 of no change:",
            "  sign         saw 1 of 2 (1 the wrong way, 0 missed); "
            "called 0 of 0 unchanged a change",
            "  significance saw 1 of 2 (1 the wrong way, 0 missed); "
            "called 0 of 0 unchanged a change",
        ]

    def test_with_no_records_it_reads_no_landsat(self, tmp_path):
        from scripts.check_trend_rules import observation_checks

        class Landsat:
            def fetch(self, *args):
                raise AssertionError("read the Landsat file with nothing to check")

        assert observation_checks("ethiopia", 0.05, tmp_path, Landsat()) == (None, [])

    def test_with_no_records_it_says_so(self, capsys):
        from scripts.check_trend_rules import report_observations

        report_observations([], "ethiopia", "region", 0.05)
        assert "No field observations for ethiopia" in capsys.readouterr().out

    def test_it_needs_a_region(self, monkeypatch):
        import sys

        import pytest

        from scripts.check_trend_rules import main

        monkeypatch.setattr(sys, "argv", ["check_trend_rules", "--observations"])
        with pytest.raises(SystemExit, match="--region"):
            main()
