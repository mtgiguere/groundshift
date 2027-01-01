"""Each trend rule read against what people on the ground saw: a vegetation
record is judged as a zone would be, on the Landsat cells in its box, over its
own years."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from groundshift.core.observations.rule_check import (
    MIN_YEARS,
    check_record,
    tally,
)
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.field_observation import FieldObservation

YEARS = np.arange(2000, 2020)
Y, X = np.array([6.05, 5.95]), np.array([38.15, 38.25])
BOX = BoundingBox(38.1, 5.9, 38.3, 6.1)  # all four cell centres
RULES = ("sign", "size", "significance", "both")

# No trend: the same values, shuffled once. Its least-squares slope is a rise of
# 0.00025 a year, but Mann-Kendall's test finds nothing (S = 9 of a possible 190).
_FLAT = np.array(
    [0.41, 0.38, 0.43, 0.40, 0.37, 0.42, 0.39, 0.44, 0.36, 0.41,
     0.40, 0.43, 0.38, 0.42, 0.37, 0.39, 0.44, 0.36, 0.41, 0.40]
)[::-1]  # fmt: skip


def _yearly(series, corrections=("region", "roy2016"), gap=0.0005):
    """Each year's NDVI, the same series in every cell; Roy et al.'s line rises gap
    a year less than the region's fit."""
    stack = []
    for i, _ in enumerate(corrections):
        drift = -gap * i * (YEARS - YEARS[0])
        stack.append(np.broadcast_to((series + drift)[:, None, None], (YEARS.size, 2, 2)))
    return xr.DataArray(
        np.stack(stack),
        dims=("correction", "year", "y", "x"),
        coords={"correction": list(corrections), "year": YEARS, "y": Y, "x": X},
        attrs={"harmonize": corrections[0]},
    )


def _record(seen="greening", years=(2000, 2019), area=BOX, crop=None):
    return FieldObservation(
        id="r1", region="ethiopia", contributor="A Union", licence="CC-BY-4.0",
        file=Path("a.yaml"), local=False, area=area, years=years, seen=seen,
        how_known="field_visit", recorded=date(2026, 12, 1), source="A report", crop=crop,
    )  # fmt: skip


def _rising(per_year):
    return 0.4 + per_year * (YEARS - YEARS[0])


class TestARecordJudged:
    def test_a_steady_rise_is_greening_by_every_rule(self):
        check = check_record(_yearly(_rising(0.004)), _record(), RULES, 0.05)
        assert (check.cells, check.years, check.skipped) == (4, 20, "")
        assert check.verdicts == dict.fromkeys(RULES, "greening")

    def test_no_trend_is_greening_by_its_sign_alone(self):
        check = check_record(_yearly(_FLAT, gap=0.0), _record("vegetation_unchanged"), RULES, 0.05)
        assert check.verdicts["sign"] == "greening"
        assert check.verdicts["significance"] == "no trend"

    def test_only_the_records_years_are_read(self):
        # Rising to 2009, then falling: people saw the fall.
        series = np.where(YEARS < 2010, _rising(0.004), _rising(0.004)[9] - 0.004 * (YEARS - 2009))
        check = check_record(_yearly(series), _record("browning", (2010, 2019)), RULES, 0.05)
        assert check.years == 10
        assert check.verdicts["significance"] == "browning"

    def test_the_evidence_is_kept(self):
        check = check_record(_yearly(_rising(0.004)), _record(), RULES, 0.05)
        assert abs(check.evidence.slope - 0.004) < 1e-9
        assert abs(check.evidence.floor - 0.0005) < 1e-9
        assert check.evidence.test.p < 0.001

    def test_only_the_cells_in_the_box_are_read(self):
        # One cell rises; the other three fall. Its box holds it alone, at each corner
        # of the grid in turn, so that every side of the box keeps a cell out.
        for (y, x), box in (
            ((5.95, 38.25), BoundingBox(38.2, 5.9, 38.3, 6.0)),
            ((6.05, 38.15), BoundingBox(38.1, 6.0, 38.2, 6.1)),
        ):
            yearly = _yearly(_rising(-0.004), corrections=("region",))
            yearly.loc[{"y": y, "x": x}] = _rising(0.004)
            check = check_record(yearly, _record(area=box), RULES, 0.05)
            assert check.cells == 1 and check.verdicts["significance"] == "greening"

    def test_the_floor_rules_are_left_out_without_both_corrections(self):
        yearly = _yearly(_rising(0.004), corrections=("region",))
        check = check_record(yearly, _record(), RULES, 0.05)
        assert set(check.verdicts) == {"sign", "significance"}


class TestARecordSkipped:
    def test_a_crop_record(self):
        check = check_record(
            _yearly(_rising(0.004)), _record("crop_declining", crop="coffee"), RULES, 0.05
        )
        assert "crop record" in check.skipped and check.verdicts == {}

    def test_too_few_years(self):
        check = check_record(_yearly(_rising(0.004)), _record(years=(2015, 2019)), RULES, 0.05)
        assert f"5 Landsat years in 2015-2019; the rules need {MIN_YEARS}" in check.skipped

    def test_years_outside_the_download(self):
        check = check_record(_yearly(_rising(0.004)), _record(years=(1960, 1975)), RULES, 0.05)
        assert "0 Landsat years" in check.skipped

    def test_a_box_holding_no_cell_centre(self):
        corner = BoundingBox(38.3, 5.8, 38.4, 5.9)
        check = check_record(_yearly(_rising(0.004)), _record(area=corner), RULES, 0.05)
        assert "no Landsat cell" in check.skipped

    def test_a_box_whose_cells_were_never_seen(self):
        yearly = _yearly(_rising(0.004)) * np.nan
        yearly.attrs["harmonize"] = "region"
        check = check_record(yearly, _record(), RULES, 0.05)
        assert "no Landsat cell" in check.skipped


class TestTheTally:
    def test_hits_misses_wrong_ways_and_false_alarms(self):
        rising, flat = _yearly(_rising(0.004)), _yearly(_FLAT, gap=0.0)
        checks = [
            check_record(rising, _record("greening"), RULES, 0.05),  # hit
            check_record(rising, _record("browning"), RULES, 0.05),  # the wrong way
            check_record(flat, _record("greening"), RULES, 0.05),  # sign: hit; test: missed
            check_record(flat, _record("vegetation_unchanged"), RULES, 0.05),  # sign: alarm
            check_record(rising, _record(years=(2015, 2019)), RULES, 0.05),  # skipped
        ]
        sign, test = tally(checks, "sign"), tally(checks, "significance")
        assert (sign.changes, sign.hits, sign.wrong_way, sign.unchanged, sign.false_alarms) == (
            3, 2, 1, 1, 1,
        )  # fmt: skip
        assert (test.changes, test.hits, test.wrong_way, test.unchanged, test.false_alarms) == (
            3, 1, 1, 1, 0,
        )  # fmt: skip
        assert test.missed == 1


def _monthly_rain(per_year):
    """Monthly rain (time, y, x) on the four cells, each year's total spread evenly
    over its months: per_year maps a year to its total, the same in every cell."""
    import pandas as pd

    times = pd.date_range("1999-01-01", "2019-12-01", freq="MS")
    values = np.array([per_year(t.year) / 12 for t in times], dtype=float)
    return xr.DataArray(
        np.broadcast_to(values[:, None, None], (times.size, 2, 2)).copy(),
        dims=("time", "y", "x"),
        coords={"time": times, "y": Y, "x": X},
    )


# A different rain total each year, with no trend in it.
_RAIN = {int(y): 600 + 300 * np.sin(1.7 * y) for y in range(1990, 2030)}
_WET = np.array([_RAIN[int(y)] for y in YEARS])


class TestRainTakenOut:
    # RESTREND (core/imagery/restrend.py): the rules judge what rain does not
    # explain in each cell's NDVI.
    def test_a_rise_that_was_only_rain_is_no_trend(self):
        # Wetter years, later: the NDVI rises with the rain and with nothing else.
        rain = {int(y): 400 + 15 * (y - 2000) + 60 * np.sin(1.7 * y) for y in YEARS}
        rain.update({1999: 400.0})
        ndvi = 0.2 + 0.0005 * np.array([rain[int(y)] for y in YEARS])
        yearly = _yearly(ndvi, gap=0.0)
        plain = check_record(yearly, _record(), RULES, 0.05)
        taken_out = check_record(yearly, _record(), RULES, 0.05, rain=_monthly_rain(rain.get))
        assert plain.verdicts["significance"] == "greening"
        assert taken_out.verdicts["significance"] == "no trend"

    def test_a_rise_beyond_the_rain_is_still_greening(self):
        ndvi = 0.2 + 0.0004 * _WET + 0.004 * (YEARS - YEARS[0])
        check = check_record(_yearly(ndvi), _record(), RULES, 0.05, rain=_monthly_rain(_RAIN.get))
        assert check.verdicts["significance"] == "greening"
        assert (check.explained, check.falls) == (4, 0)

    def test_the_cells_rain_does_not_explain_are_left_out(self):
        ndvi = 0.2 + 0.0004 * _WET + 0.004 * (YEARS - YEARS[0])
        yearly = _yearly(ndvi, corrections=("region",))
        flat = 0.3 + 0.01 * np.cos(2.3 * YEARS)
        yearly.loc[{"y": 5.95}] = np.broadcast_to(flat[:, None], (YEARS.size, 2))
        check = check_record(yearly, _record(), RULES, 0.05, rain=_monthly_rain(_RAIN.get))
        assert (check.cells, check.explained) == (4, 2)
        assert check.verdicts["significance"] == "greening"

    def test_a_record_rain_explains_nowhere_is_not_judged(self):
        flat = 0.3 + 0.01 * np.cos(2.3 * YEARS)
        check = check_record(
            _yearly(flat, gap=0.0), _record(), RULES, 0.05, rain=_monthly_rain(_RAIN.get)
        )
        assert check.verdicts == {}
        assert check.skipped == "rain explains the NDVI of none of its 4 cells (0 fall with rain)"

    def test_cells_greener_in_dry_years_are_counted(self):
        check = check_record(
            _yearly(0.6 - 0.0004 * _WET, gap=0.0), _record(), RULES, 0.05,
            rain=_monthly_rain(_RAIN.get),
        )  # fmt: skip
        assert (check.explained, check.falls) == (0, 4)
        assert "4 fall with rain" in check.skipped

    def test_the_rain_is_fitted_on_the_records_own_years(self):
        # NDVI greens with the rain from 2010 and browned with it before: fitted on
        # all twenty years, the rain would explain none of it.
        ndvi = np.where(YEARS >= 2010, 0.2 + 0.0004 * _WET, 0.68 - 0.0004 * _WET)
        check = check_record(
            _yearly(ndvi, gap=0.0), _record("vegetation_unchanged", (2010, 2019)), RULES, 0.05,
            rain=_monthly_rain(_RAIN.get),
        )  # fmt: skip
        assert check.explained == 4

    def test_only_the_boxs_cells_are_fitted(self, monkeypatch):
        # The best-window search over a whole region takes minutes; a box, seconds.
        from groundshift.core.observations import rule_check

        fitted = []
        real = rule_check.residual_years

        def watched(yearly, *args):
            fitted.append((yearly.y.values.tolist(), yearly.x.values.tolist()))
            return real(yearly, *args)

        monkeypatch.setattr(rule_check, "residual_years", watched)
        ndvi = 0.2 + 0.0004 * _WET + 0.004 * (YEARS - YEARS[0])
        one = BoundingBox(38.2, 5.9, 38.3, 6.0)  # the cell at 5.95, 38.25
        check = check_record(
            _yearly(ndvi), _record(area=one), RULES, 0.05, rain=_monthly_rain(_RAIN.get)
        )
        assert fitted == [([5.95], [38.25])]
        assert (check.cells, check.explained) == (1, 1)
        assert check.verdicts["significance"] == "greening"

    def test_the_same_cells_trend_with_the_rain_in_is_kept(self):
        # Two cells the rain explains, rising 0.004 a year beyond it; two it does not,
        # falling. The trend with the rain in is the first two's alone.
        ndvi = 0.2 + 0.0004 * _WET + 0.004 * (YEARS - YEARS[0])
        yearly = _yearly(ndvi, corrections=("region",))
        other = 0.9 + 0.01 * np.cos(2.3 * YEARS) - 0.02 * (YEARS - YEARS[0])
        yearly.loc[{"y": 5.95}] = np.broadcast_to(other[:, None], (YEARS.size, 2))
        check = check_record(yearly, _record(), RULES, 0.05, rain=_monthly_rain(_RAIN.get))
        assert check.explained == 2
        assert check.with_rain == pytest.approx(np.polyfit(YEARS, ndvi, 1)[0])

    def test_rain_on_other_cells_is_refused(self):
        rain = _monthly_rain(_RAIN.get)
        with pytest.raises(ValueError, match="not on the NDVI's cells"):
            check_record(
                _yearly(_FLAT), _record(), RULES, 0.05, rain=rain.assign_coords(x=rain.x + 0.1)
            )

    def test_without_rain_nothing_is_counted(self):
        check = check_record(_yearly(_rising(0.004)), _record(), RULES, 0.05)
        assert (check.explained, check.falls, check.with_rain) == (None, None, None)
