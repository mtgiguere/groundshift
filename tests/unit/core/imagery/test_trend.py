"""The per-cell least-squares trend of yearly NDVI (core/imagery/trend.py)."""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.imagery.trend import ols_slope


class TestOlsSlope:
    def test_returns_dataarray(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((2, 2), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        result = ols_slope(ndvi)
        assert isinstance(result, xr.DataArray)

    def test_positive_trend_for_increasing_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = ols_slope(ndvi)
        assert float(slope.values[0, 0]) > 0

    def test_negative_trend_for_declining_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.6 - i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = ols_slope(ndvi)
        assert float(slope.values[0, 0]) < 0

    def test_slope_magnitude_is_correct(self):
        # Perfect linear increase of 0.01 NDVI/year
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = ols_slope(ndvi)
        assert float(slope.values[0, 0]) == pytest.approx(0.01, abs=1e-6)


class TestOlsSlopeWithMissingYears:
    # The slope summed ndvi x (year - mean year) over all years: a year with no
    # clear scene counted as NDVI 0, and the years were centred on all of them.
    def test_a_missing_year_is_left_out_not_counted_as_zero(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        values = np.array([0.40, np.nan, 0.42, 0.43, 0.44])
        ndvi = xr.DataArray(
            values.reshape(5, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        seen = np.isfinite(values)
        expected = np.polyfit(years[seen], values[seen], 1)[0]
        assert float(ols_slope(ndvi).values[0, 0]) == pytest.approx(expected)

    def test_each_pixel_is_fitted_on_its_own_years(self):
        years = np.array([2010, 2011, 2012, 2013, 2014, 2015])
        a = np.array([0.30, 0.35, np.nan, 0.31, np.nan, 0.40])
        b = np.array([np.nan, 0.60, 0.58, 0.55, 0.57, np.nan])
        ndvi = xr.DataArray(
            np.stack([a, b], axis=1).reshape(6, 1, 2),
            dims=["time", "y", "x"],
            coords={"time": years},
        )
        slope = ols_slope(ndvi).values[0]
        for got, values in zip(slope, (a, b), strict=True):
            seen = np.isfinite(values)
            assert got == pytest.approx(np.polyfit(years[seen], values[seen], 1)[0])

    def test_a_pixel_seen_in_fewer_than_two_years_has_no_trend(self):
        years = np.array([2010, 2011, 2012])
        values = np.array([np.nan, 0.5, np.nan])
        ndvi = xr.DataArray(
            values.reshape(3, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        assert np.isnan(ols_slope(ndvi).values[0, 0])
