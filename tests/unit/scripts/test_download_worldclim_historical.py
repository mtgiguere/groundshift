"""Helpers for building a baseline period from WorldClim's historical monthly weather."""

import numpy as np
import pytest

from scripts.ingest.download_worldclim_historical import (
    _decade_zip_url,
    _decades,
    _monthly_means,
    _parse_period,
    _year_month,
)


def test_gaez_periods_parse():
    assert _parse_period("1981-2000") == (1981, 2000)
    assert _parse_period("2001-2020") == (2001, 2020)


@pytest.mark.parametrize("period", ["1950-1980", "2001-2022", "2000-1981", "1981_2000", "nonsense"])
def test_periods_outside_the_data_or_malformed_are_refused(period):
    # WorldClim's historical monthly series (CRU-TS 4.06) covers 1960-2021.
    with pytest.raises(ValueError, match="1960-2021"):
        _parse_period(period)


def test_decades_cover_the_period_using_worldclims_zip_names():
    assert _decades(1981, 2000) == ["1980-1989", "1990-1999", "2000-2009"]
    assert _decades(2001, 2020) == ["2000-2009", "2010-2019", "2020-2021"]


def test_decade_zip_url():
    assert _decade_zip_url("tmax", "1990-1999") == (
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m/"
        "wc2.1_cruts4.06_10m_tmax_1990-1999.zip"
    )


def test_year_and_month_come_from_the_member_name():
    assert _year_month("wc2.1_10m_prec_2020-07.tif") == (2020, 7)


def test_monthly_means_average_each_calendar_month_over_the_years_in_the_period():
    # Two years of January at 1 and 3 -> 2; a year outside the period is ignored.
    grids = {
        (1981, 1): np.full((2, 2), 1.0),
        (1982, 1): np.full((2, 2), 3.0),
        (1980, 1): np.full((2, 2), 100.0),
    }
    means = _monthly_means(grids.items(), 1981, 2000)
    assert set(means) == {1}
    np.testing.assert_allclose(means[1], 2.0)


def test_a_cell_missing_in_any_year_stays_missing():
    a = np.array([[1.0, np.nan]])
    b = np.array([[3.0, 5.0]])
    means = _monthly_means([((1981, 1), a), ((1982, 1), b)], 1981, 2000)
    assert means[1][0, 0] == pytest.approx(2.0)
    assert np.isnan(means[1][0, 1])
