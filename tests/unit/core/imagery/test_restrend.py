"""RESTREND: each cell's yearly NDVI less what that year's rain explains."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from groundshift.core.imagery.restrend import (
    FALLS,
    FITS,
    NO_FIT,
    RainChoice,
    rain_fit,
    residual_years,
    yearly_rain,
)

YEARS = np.arange(2000, 2020)


def monthly(per_month, first=1999, last=2019, cells=1):
    """Monthly rain (time, y, x): per_month(year, month) mm, the same in every cell
    unless it returns a list (one value a cell)."""
    times = pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS")
    values = np.array([np.broadcast_to(per_month(t.year, t.month), (cells,)) for t in times])
    return xr.DataArray(
        values.reshape(len(times), 1, cells).astype(float),
        dims=("time", "y", "x"),
        coords={"time": times, "y": [9.05], "x": 38.05 + 0.1 * np.arange(cells)},
    )


def ndvi(values):
    """Yearly NDVI (year, y, x) from rows of one value a cell."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return xr.DataArray(
        values[:, None, :],
        dims=("year", "y", "x"),
        coords={"year": YEARS, "y": [9.05], "x": 38.05 + 0.1 * np.arange(values.shape[1])},
    )


# A different rain total each year, with no trend in it.
RAIN = {int(y): 600 + 300 * np.sin(1.7 * y) for y in range(1990, 2030)}


def rain_by_year(year, month):
    return RAIN[year] / 12


class TestYearlyRain:
    def test_the_calendar_year(self):
        rain = monthly(lambda y, m: y * 0 + m)  # each month's number
        total = yearly_rain(rain, months=12, offset=0)
        assert list(total.year.values) == list(range(1999, 2020))
        assert float(total.sel(year=2005).squeeze()) == pytest.approx(78)  # 1 + ... + 12

    def test_a_window_ending_before_december_reaches_into_the_year_before(self):
        rain = monthly(lambda y, m: 1000 * (y == 2004) + m)
        # 12 months ending in August 2005: September 2004 to August 2005.
        total = float(yearly_rain(rain, months=12, offset=4).sel(year=2005).squeeze())
        assert total == pytest.approx(4 * 1000 + 78)

    def test_a_short_window(self):
        rain = monthly(lambda y, m: m)
        assert float(yearly_rain(rain, months=3, offset=0).sel(year=2005).squeeze()) == 33

    def test_a_window_before_the_first_month_has_no_rain(self):
        rain = monthly(lambda y, m: m)
        assert np.isnan(float(yearly_rain(rain, months=12, offset=4).sel(year=1999).squeeze()))

    def test_a_missing_month_leaves_its_windows_without_rain(self):
        rain = monthly(lambda y, m: m)
        rain[(rain.time.dt.year == 2005) & (rain.time.dt.month == 6)] = np.nan
        total = yearly_rain(rain, months=12, offset=0)
        assert np.isnan(float(total.sel(year=2005).squeeze()))
        assert float(total.sel(year=2006).squeeze()) == 78

    def test_a_month_absent_from_the_file_is_missing_too(self):
        rain = monthly(lambda y, m: m)
        rain = rain.isel(time=rain.time != np.datetime64("2005-06-01"))
        assert np.isnan(float(yearly_rain(rain, months=12, offset=0).sel(year=2005).squeeze()))


class TestRainFit:
    def test_a_cell_rain_explains_keeps_what_rain_does_not(self):
        rain = monthly(rain_by_year)
        trend = 0.002 * (YEARS - YEARS[0])
        fitted = rain_fit(ndvi(0.2 + 0.0004 * np.array([RAIN[y] for y in YEARS]) + trend), rain)
        assert int(fitted.status.squeeze()) == FITS
        residual = fitted.residuals.squeeze().values
        # The trend is left, give or take what the fit took for rain.
        assert np.polyfit(YEARS, residual, 1)[0] == pytest.approx(0.002, rel=0.05)
        assert float(fitted.slope.squeeze()) == pytest.approx(0.0004, rel=0.05)

    def test_a_cell_rain_does_not_explain_has_no_residuals(self):
        rain = monthly(rain_by_year)
        flat = 0.3 + 0.01 * np.cos(2.3 * YEARS)  # unrelated to the rain
        fitted = rain_fit(ndvi(flat), rain)
        assert int(fitted.status.squeeze()) == NO_FIT
        assert float(fitted.p.squeeze()) >= 0.05
        assert fitted.residuals.isnull().all()

    def test_a_cell_greener_in_dry_years_is_set_apart(self):
        # Water-limited vegetation greens with rain; a significant fall is
        # "unexpected" (TSS.RESTREND) and is not read as RESTREND.
        rain = monthly(rain_by_year)
        fitted = rain_fit(ndvi(0.6 - 0.0004 * np.array([RAIN[y] for y in YEARS])), rain)
        assert int(fitted.status.squeeze()) == FALLS
        assert fitted.residuals.isnull().all()

    def test_each_cell_has_its_own_fit(self):
        rain = monthly(rain_by_year, cells=2)
        wet = np.array([RAIN[y] for y in YEARS])
        two = np.column_stack([0.2 + 0.0004 * wet, 0.3 + 0.01 * np.cos(2.3 * YEARS)])
        fitted = rain_fit(ndvi(two), rain)
        assert fitted.status.squeeze().values.tolist() == [FITS, NO_FIT]

    def test_the_p_is_the_slopes_t_test(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        noise = 0.03 * np.cos(2.3 * YEARS)
        values = 0.2 + 0.0001 * wet + noise
        fitted = rain_fit(ndvi(values), rain)
        b, a = np.polyfit(wet, values, 1)
        sse = ((values - a - b * wet) ** 2).sum()
        se = np.sqrt(sse / (len(wet) - 2) / ((wet - wet.mean()) ** 2).sum())
        from groundshift.core.imagery.student_t import two_sided_p

        assert float(fitted.p.squeeze()) == pytest.approx(float(two_sided_p(b / se, 18.0)))
        assert float(fitted.slope.squeeze()) == pytest.approx(b)

    def test_alpha_sets_what_counts_as_explained(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        values = 0.2 + 0.0001 * wet + 0.03 * np.cos(2.3 * YEARS)
        p = float(rain_fit(ndvi(values), rain).p.squeeze())
        assert int(rain_fit(ndvi(values), rain, alpha=p * 1.01).status.squeeze()) == FITS
        assert int(rain_fit(ndvi(values), rain, alpha=p * 0.99).status.squeeze()) == NO_FIT

    def test_a_year_without_ndvi_or_rain_is_left_out(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        values = 0.2 + 0.0004 * wet + 0.002 * (YEARS - YEARS[0])
        values[3] = np.nan
        rain[(rain.time.dt.year == 2010) & (rain.time.dt.month == 2)] = np.nan
        fitted = rain_fit(ndvi(values), rain)
        residual = fitted.residuals.squeeze()
        assert int(fitted.status.squeeze()) == FITS
        assert np.isnan(float(residual.sel(year=2003)))
        assert np.isnan(float(residual.sel(year=2010)))
        assert int(residual.notnull().sum()) == 18

    def test_too_few_years_is_no_fit(self):
        rain = monthly(rain_by_year)
        values = np.full(len(YEARS), np.nan)
        values[:2] = [0.3, 0.4]
        fitted = rain_fit(ndvi(values), rain)
        assert int(fitted.status.squeeze()) == NO_FIT
        assert np.isnan(float(fitted.slope.squeeze()))
        assert np.isnan(float(fitted.r2.squeeze()))

    def test_rain_the_same_every_year_is_no_fit(self):
        rain = monthly(lambda y, m: 50.0)
        fitted = rain_fit(ndvi(0.2 + 0.002 * (YEARS - YEARS[0])), rain)
        assert int(fitted.status.squeeze()) == NO_FIT
        # Not a perfect fit: no fit at all, so the best-window search cannot pick it.
        assert np.isnan(float(fitted.r2.squeeze()))

    def test_the_p_counts_only_the_years_with_both(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        values = 0.2 + 0.0001 * wet + 0.03 * np.cos(2.3 * YEARS)
        rain[(rain.time.dt.year == 2010) & (rain.time.dt.month == 2)] = np.nan
        fitted = rain_fit(ndvi(values), rain)
        keep = YEARS != 2010
        x, y = wet[keep], values[keep]
        b, a = np.polyfit(x, y, 1)
        sse = ((y - a - b * x) ** 2).sum()
        se = np.sqrt(sse / (keep.sum() - 2) / ((x - x.mean()) ** 2).sum())
        from groundshift.core.imagery.student_t import two_sided_p

        assert float(fitted.p.squeeze()) == pytest.approx(float(two_sided_p(b / se, 17.0)))

    def test_a_perfect_fit_fits(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        fitted = rain_fit(ndvi(0.2 + 0.0004 * wet), rain)
        assert int(fitted.status.squeeze()) == FITS
        assert np.abs(fitted.residuals.values).max() < 1e-9


class TestLogFit:
    # Wessels et al. (2007): NDVI against the log of rain, since growth may not keep
    # rising in step at high rain.
    def test_ndvi_in_step_with_the_log_of_rain(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        values = 0.1 + 0.05 * np.log(wet)
        log = rain_fit(ndvi(values), rain, RainChoice(fit="log"))
        linear = rain_fit(ndvi(values), rain, RainChoice(fit="linear"))
        assert np.abs(log.residuals.values).max() < 1e-9
        assert np.abs(linear.residuals.values).max() > 1e-4

    def test_a_dry_year_has_no_log(self):
        rain = monthly(lambda y, m: 0.0 if y == 2005 else RAIN[y] / 12)
        wet = np.array([RAIN[y] for y in YEARS])
        fitted = rain_fit(ndvi(0.1 + 0.05 * np.log(wet)), rain, RainChoice(fit="log"))
        assert int(fitted.status.squeeze()) == FITS
        assert np.isnan(float(fitted.residuals.squeeze().sel(year=2005)))


class TestBestWindow:
    # TSS.RESTREND's way: try each window up to 12 months long ending up to 4 months
    # before the year's end, and keep the one that explains most with rain greening.
    def test_the_window_that_explains_most(self):
        # NDVI follows September to August rain; calendar-year rain explains less,
        # and so does any part of the twelve months, whose months each stray.
        stray = np.random.default_rng(3).normal(0, 20, (40, 12))
        stray -= stray.mean(axis=1, keepdims=True)

        def per_month(year, month):
            ending = year + (month >= 9)  # the September-to-August year it falls in
            return RAIN[ending] / 12 + stray[ending - 1990, (month + 3) % 12]

        rain = monthly(per_month)
        wet = np.array([RAIN[y] for y in YEARS])
        values = 0.2 + 0.0004 * wet + 0.002 * (YEARS - YEARS[0])
        best = rain_fit(ndvi(values), rain, RainChoice(window="best"))
        year = rain_fit(ndvi(values), rain, RainChoice(window="year"))
        assert (int(best.months.squeeze()), int(best.offset.squeeze())) == (12, 4)
        assert float(best.r2.squeeze()) > float(year.r2.squeeze())
        assert np.polyfit(YEARS, best.residuals.squeeze().values, 1)[0] == pytest.approx(
            0.002, rel=0.05
        )

    def test_rain_greening_is_preferred_to_a_closer_fall(self):
        # January to April rain browns the cell closely, December's greens it
        # loosely (made independent of January to April's over the years fitted):
        # the greening window is kept, as TSS.RESTREND keeps it.
        dry = np.array([RAIN[y] for y in YEARS])
        raw = np.cos(2.9 * YEARS)
        centred_dry, centred_raw = dry - dry.mean(), raw - raw.mean()
        apart = centred_raw - centred_dry * (centred_raw @ centred_dry) / (
            centred_dry @ centred_dry
        )
        december = 400 + 300 * apart / np.abs(apart).max()
        by_year = dict(zip(YEARS.tolist(), december))

        def per_month(year, month):
            if month <= 4:
                return RAIN[year] / 4
            return by_year.get(year, 400.0) if month == 12 else 50.0

        values = 0.6 - 0.0004 * dry + 0.00002 * december
        best = rain_fit(ndvi(values), monthly(per_month), RainChoice(window="best"))
        # Windows of one to eight months ending in December hold December's rain
        # and none of January to April's (May to November's never changes).
        assert int(best.offset.squeeze()) == 0
        assert int(best.months.squeeze()) <= 8
        assert float(best.slope.squeeze()) > 0
        assert float(best.r2.squeeze()) < np.corrcoef(dry, values)[0, 1] ** 2

    def test_one_month_can_be_the_window(self):
        # NDVI follows December's rain alone; the other months' rain strays at random.
        stray = np.random.default_rng(5).uniform(0, 100, (40, 12))
        december = {y: 50 + RAIN[y] / 4 for y in RAIN}

        def per_month(year, month):
            return december[year] if month == 12 else stray[year - 1990, month - 1]

        values = 0.2 + 0.001 * np.array([december[y] for y in YEARS])
        best = rain_fit(ndvi(values), monthly(per_month), RainChoice(window="best"))
        assert (int(best.months.squeeze()), int(best.offset.squeeze())) == (1, 0)

    def test_a_tie_goes_to_the_window_ending_later_then_the_longer(self):
        # Rain falls only in December: every window ending in December holds the same
        # rain, so all twelve tie exactly.
        def per_month(year, month):
            return RAIN[year] if month == 12 else 0.0

        values = 0.2 + 0.0004 * np.array([RAIN[y] for y in YEARS])
        best = rain_fit(ndvi(values), monthly(per_month), RainChoice(window="best"))
        assert (int(best.months.squeeze()), int(best.offset.squeeze())) == (12, 0)

    def test_the_calendar_year_is_twelve_months_ending_in_december(self):
        rain = monthly(rain_by_year)
        fitted = rain_fit(ndvi(0.2 + 0.0004 * np.array([RAIN[y] for y in YEARS])), rain)
        assert (int(fitted.months.squeeze()), int(fitted.offset.squeeze())) == (12, 0)


class TestBestWindowsChance:
    """A cell's best window is the best of many, so its p allows for the search."""

    CELLS = 300

    def _noise(self):
        rng = np.random.default_rng(3)
        rain = monthly(lambda y, m: rng.gamma(2.0, 40.0, self.CELLS), cells=self.CELLS)
        return ndvi(0.4 + 0.05 * rng.normal(size=(YEARS.size, self.CELLS))), rain

    def test_noise_passes_no_more_often_than_alpha_says(self):
        fit = rain_fit(*self._noise(), RainChoice("best"), alpha=0.05)
        # 5%, give or take three standard errors of 300 cells (3.8 points).
        assert 0.012 < float((fit.status != NO_FIT).mean()) < 0.088

    def test_rain_that_does_drive_ndvi_still_passes(self):
        greens, rain = self._noise()
        summer = yearly_rain(rain, months=3, offset=3).sel(year=YEARS)
        fit = rain_fit(greens + 0.002 * summer.values, rain, RainChoice("best"))
        assert float((fit.status == FITS).mean()) > 0.95

    def test_a_cells_p_does_not_depend_on_its_neighbours(self):
        greens, rain = self._noise()
        some = slice(40, 45)
        whole = rain_fit(greens, rain, RainChoice("best"))
        part = rain_fit(greens.isel(x=some), rain.isel(x=some), RainChoice("best"))
        np.testing.assert_array_equal(part.p.values, whole.p.values[:, some])

    def test_a_cell_with_too_few_years_has_no_p(self):
        greens, rain = self._noise()
        greens[:, 0, 0] = np.nan
        greens[2:, 0, 1] = np.nan
        fit = rain_fit(greens, rain, RainChoice("best"))
        assert np.isnan(fit.p.values[0, :2]).all()
        assert (fit.status.values[0, :2] == NO_FIT).all()


class TestResidualYears:
    def test_each_correction_is_fitted_on_its_own(self):
        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        one = ndvi(0.2 + 0.0004 * wet + 0.002 * (YEARS - YEARS[0]))
        other = ndvi(0.3 + 0.01 * np.cos(2.3 * YEARS))
        yearly = xr.concat([one, other], dim="correction").assign_coords(
            correction=["region", "none"]
        )
        yearly = yearly.transpose("correction", "year", "y", "x")
        yearly.attrs = {"harmonize": "region", "source": "Landsat"}
        residuals, status = residual_years(yearly, rain)
        assert residuals.dims == yearly.dims
        assert residuals.attrs["harmonize"] == "region"
        assert "rain" in residuals.attrs["restrend"]
        assert status.sel(correction="region").squeeze().item() == FITS
        assert status.sel(correction="none").squeeze().item() == NO_FIT
        assert residuals.sel(correction="none").isnull().all()

    def test_rain_on_other_cells_is_refused(self):
        rain = monthly(rain_by_year)
        yearly = ndvi(0.2 + 0.002 * (YEARS - YEARS[0])).expand_dims(correction=["region"])
        yearly = yearly.assign_coords(x=[39.05])
        yearly.attrs = {"harmonize": "region"}
        with pytest.raises(ValueError, match="cells"):
            residual_years(yearly, rain)

    def test_an_unknown_window_or_fit_is_refused(self):
        with pytest.raises(ValueError, match="year or best"):
            RainChoice(window="season")
        with pytest.raises(ValueError, match="linear or log"):
            RainChoice(fit="square")


class TestTrendWithRainTakenOut:
    def test_the_trend_becomes_the_residuals_trend(self):
        from groundshift.core.imagery.restrend import trend_without_rain
        from groundshift.models.trend_result import TrendResult

        rain = monthly(rain_by_year)
        wet = np.array([RAIN[y] for y in YEARS])
        yearly = ndvi(0.2 + 0.0004 * wet + 0.002 * (YEARS - YEARS[0])).expand_dims(
            correction=["region"]
        )
        yearly.attrs = {"harmonize": "region"}
        plain = TrendResult(slope=yearly.isel(correction=0, year=0) * 0 + 9.0, yearly=yearly)
        trend = trend_without_rain(plain, rain)
        assert float(trend.slope.squeeze()) == pytest.approx(0.002, rel=0.05)
        assert "RESTREND" in trend.yearly.attrs["restrend"]
        assert trend.yearly.attrs["harmonize"] == "region"

    def test_a_trend_without_its_years_is_refused(self):
        from groundshift.core.imagery.restrend import trend_without_rain
        from groundshift.models.trend_result import TrendResult

        with pytest.raises(ValueError, match="each year's NDVI"):
            trend_without_rain(
                TrendResult(slope=ndvi(YEARS * 0.0).isel(year=0)), monthly(rain_by_year)
            )


class TestLabels:
    def test_the_default(self):
        assert RainChoice().label() == "calendar-year rain, linear fit"

    def test_the_others(self):
        assert RainChoice("best", "log").label() == "each cell's best rain window, log fit"
