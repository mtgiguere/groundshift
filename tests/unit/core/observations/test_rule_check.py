"""Each trend rule read against what people on the ground saw: a vegetation
record is judged as a zone would be, on the Landsat cells in its box, over its
own years."""

from datetime import date
from pathlib import Path

import numpy as np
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
