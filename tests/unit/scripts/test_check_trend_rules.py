"""The zone trend rules measured without ground truth (scripts/check_trend_rules.py)."""

import numpy as np
import pytest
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

    def _rain(self):
        import pandas as pd

        times = pd.date_range("1999-01-01", "2019-12-01", freq="MS")
        per_year = {y: 600 + 300 * np.sin(1.7 * y) for y in range(1999, 2020)}
        values = np.array([per_year[t.year] / 12 for t in times])
        return xr.DataArray(
            np.broadcast_to(values[:, None, None], (times.size, 2, 2)).copy(),
            dims=("time", "y", "x"),
            coords={"time": times, "y": [6.05, 5.95], "x": [38.15, 38.25]},
        ), per_year

    def _rainy_yearly(self):
        rain, per_year = self._rain()
        wet = np.array([per_year[int(y)] for y in self._YEARS])
        yearly = self._yearly()
        return yearly + (0.0004 * wet)[None, :, None, None], rain

    def test_with_rain_taken_out_the_rules_judge_the_residuals(self, tmp_path):
        from groundshift.core.imagery.restrend import RainChoice
        from scripts.check_trend_rules import observation_checks

        self._write(tmp_path, "ethiopia", [self._record("up", "greening", (2000, 2019))])
        yearly, rain = self._rainy_yearly()

        class Landsat:
            def fetch(self, variable, region, time_range):
                return yearly

        _, checks = observation_checks(
            "ethiopia", 0.05, tmp_path, Landsat(), restrend=RainChoice(), rain=rain
        )
        assert (checks[0].explained, checks[0].falls) == (4, 0)
        assert checks[0].verdicts["significance"] == "greening"

    def test_the_rain_is_read_only_with_records_to_check(self, tmp_path, monkeypatch):
        import scripts.check_trend_rules as ctr
        from groundshift.core.imagery.restrend import RainChoice

        def no_read(region):
            raise AssertionError("read the rain with nothing to check")

        monkeypatch.setattr(ctr, "monthly_rain", no_read)
        assert ctr.observation_checks("ethiopia", 0.05, tmp_path, restrend=RainChoice()) == (
            None,
            [],
        )

    def test_the_region_rain_is_read_when_none_is_given(self, tmp_path, monkeypatch):
        import scripts.check_trend_rules as ctr
        from groundshift.core.imagery.restrend import RainChoice

        self._write(tmp_path, "ethiopia", [self._record("up", "greening", (2000, 2019))])
        yearly, rain = self._rainy_yearly()
        asked = []
        monkeypatch.setattr(ctr, "monthly_rain", lambda region: asked.append(region) or rain)

        class Landsat:
            def fetch(self, variable, region, time_range):
                return yearly

        _, checks = ctr.observation_checks(
            "ethiopia", 0.05, tmp_path, Landsat(), restrend=RainChoice()
        )
        assert asked == ["ethiopia"]
        assert checks[0].explained == 4

    def test_the_report_says_the_rain_was_taken_out(self, capsys):
        from datetime import date
        from pathlib import Path

        from groundshift.core.imagery.restrend import RainChoice
        from groundshift.core.observations.rule_check import check_record
        from groundshift.models.bounding_box import BoundingBox
        from groundshift.models.field_observation import FieldObservation
        from scripts.check_trend_rules import report_observations

        yearly, rain = self._rainy_yearly()
        record = FieldObservation(
            id="up", region="ethiopia", contributor="A Union", licence="CC-BY-4.0",
            file=Path("a-union.yaml"), local=False, area=BoundingBox(38.1, 5.9, 38.3, 6.1),
            years=(2000, 2019), seen="greening", how_known="published_study",
            recorded=date(2026, 12, 1), source="A study",
        )  # fmt: skip
        flat = yearly * 0 + 0.3 + (0.01 * np.cos(2.3 * self._YEARS))[None, :, None, None]
        checks = [
            check_record(yearly, record, ("sign", "significance"), 0.05, rain=rain),
            check_record(flat, record, ("sign", "significance"), 0.05, rain=rain),
        ]
        report_observations(checks, "ethiopia", "region", 0.05, restrend=RainChoice())
        out = capsys.readouterr().out.splitlines()
        assert out[:3] == [
            "Field observations against the trend rules, ethiopia: each record's own years,",
            "the trend under the region correction, significance at alpha 0.05,",
            "with rain taken out (RESTREND: calendar-year rain, linear fit; CHIRPS v3).",
        ]
        assert out[4].startswith(
            "  a-union: up  greening 2000-2019  4 cells, rain explains 4 (0 fall with rain), "
            "20 years  trend +0.00"
        )
        assert "/yr (+0.00" in out[4] and " with the rain in)" in out[4]
        assert out[6] == (
            "  a-union: up  greening 2000-2019  not judged: rain explains the NDVI of none of "
            "its 4 cells (0 fall with rain)"
        )

    def test_rain_options_without_restrend_are_refused(self, monkeypatch):
        import sys

        import pytest

        from scripts.check_trend_rules import main

        for option in (["--rain-window", "best"], ["--rain-fit", "log"]):
            monkeypatch.setattr(
                sys,
                "argv",
                ["check_trend_rules", "--observations", "--region", "ethiopia", *option],
            )
            with pytest.raises(SystemExit, match="--restrend"):
                main()

    def test_restrend_passes_its_choices(self, monkeypatch):
        import sys

        import scripts.check_trend_rules as ctr

        seen = {}

        def fake(region, alpha, *args, restrend=None, **kwargs):
            seen["restrend"] = restrend
            return "region", []

        monkeypatch.setattr(ctr, "observation_checks", fake)
        monkeypatch.setattr(
            sys,
            "argv",
            ["c", "--observations", "--region", "ethiopia", "--restrend", "--rain-window",
             "best", "--rain-fit", "log"],
        )  # fmt: skip
        ctr.main()
        assert (seen["restrend"].window, seen["restrend"].fit) == ("best", "log")

    def test_restrend_defaults(self, monkeypatch):
        import sys

        import scripts.check_trend_rules as ctr

        seen = {}
        monkeypatch.setattr(
            ctr,
            "observation_checks",
            lambda region, alpha, *a, restrend=None, **k: seen.update(r=restrend) or ("r", []),
        )
        monkeypatch.setattr(sys, "argv", ["c", "--observations", "--region", "x", "--restrend"])
        ctr.main()
        assert (seen["r"].window, seen["r"].fit) == ("year", "linear")


class TestZonesWithRainTakenOut:
    """--restrend in the zone measures: the zones' trend is RESTREND's."""

    def _run(self, monkeypatch, argv, rain):
        import sys

        import scripts.check_trend_rules as ctr
        from groundshift.models.describe_result import DescribeResult
        from groundshift.models.suitability_result import SuitabilityResult
        from groundshift.models.trend_result import TrendResult

        helper = TestAgainstFieldObservations()
        yearly, monthly = helper._rainy_yearly()
        score = yearly.isel(correction=0, year=0, drop=True) * 0 + 1.0
        describe = DescribeResult(
            suitability=SuitabilityResult(score=score, confidence=score),
            trend=TrendResult(slope=score * 0 + 9.0, yearly=yearly),
        )
        seen = {}
        monkeypatch.setattr(ctr, "real_zones", lambda crop, region: (describe, []))
        monkeypatch.setattr(ctr, "monthly_rain", rain(monthly))
        monkeypatch.setattr(ctr, "measure", lambda d, zones, **k: seen.update(trend=d.trend) or [])
        monkeypatch.setattr(ctr, "report", lambda *a: None)
        monkeypatch.setattr(sys, "argv", ["c", "--crop", "coffee", "--region", "ethiopia", *argv])
        ctr.main()
        return seen["trend"]

    def test_the_zones_are_judged_on_the_residuals(self, monkeypatch, capsys):
        trend = self._run(monkeypatch, ["--restrend"], lambda m: lambda region: m)
        assert "RESTREND" in trend.yearly.attrs["restrend"]
        assert float(trend.slope.median()) == pytest.approx(0.004, rel=0.05)
        assert "With rain taken out (RESTREND: calendar-year rain" in capsys.readouterr().out

    def test_without_restrend_the_trend_is_the_ndvis(self, monkeypatch):
        trend = self._run(monkeypatch, [], lambda m: lambda region: m)
        assert float(trend.slope.median()) == 9.0

    def test_no_rain_file_says_what_to_run(self, monkeypatch):
        def missing(monthly):
            def read(region):
                raise FileNotFoundError("CHIRPS file not found: run download_chirps.py")

            return read

        with pytest.raises(SystemExit, match="Required data not found: CHIRPS"):
            self._run(monkeypatch, ["--restrend"], missing)
